"""Supervisor 节点：派活决策、受限 JSON 解析与 FINISH 回退（规格 §8.10.1）。

架构位置：本模块位于 core/agents/ 包，上游是 build_multi_graph（绑节点与
路由）；下游是 core/parsing.py（call_json）与 agents/reports.py（渲染与蒸馏）。

依赖边界：允许依赖 core/types.py、core/settings.py、core/parsing.py、
agents/reports.py 与 nodes.py 的持久化助手；禁止依赖 tools/（主管无工具——
层级强制在代码层就是「不 import 工具」）。

关键概念：
    - 「预算优先于一切决策」：is_exhausted 命中时直接 FINISH，不问 LLM
      （规格 §8.10.4：预算是全局仲裁者）——这一步在 LLM 调用之前。
    - 「受限 JSON」：supervisor 只输出 {"next_agent","instruction"} 两个键；
      next_agent 只允许四个值（locator|repairer|critic|FINISH），非法值与
      解析失败一律回退 FINISH（保守收尾，不猜、不重试到死，§10.6）。
    - 「instruction 自包含」：下一个子 Agent 看不到 reports 全量，supervisor
      必须把关键信息（诊断结论/审查意见/测试状态）蒸馏进 instruction。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from codefix.core.agents.reports import distill_from_reports, render_reports
from codefix.core.parsing import call_json
from codefix.core.types import Message, Step, Usage

if TYPE_CHECKING:
    from codefix.core.nodes import GraphDeps

# 允许的派活目标（规格 §8.10.1 第 3 步）
_ALLOWED_AGENTS = ("locator", "repairer", "critic", "FINISH")

_SUPERVISOR_FALLBACK_TEMPLATE = """你是多 Agent 修复任务的主管。你没有工具，只能派活和收报告。

# 任务信息
{task}

# 下属已交回的结构化报告
{reports}

# 已派活次数
hops = {hops}（上限 6，超过必须 FINISH）

# 剩余预算
{budget_summary}

# 输出格式（严格 JSON）
{{"next_agent": "locator", "instruction": "给该下属的完整指令（自包含）"}}
next_agent 只允许四个值：locator | repairer | critic | FINISH。"""


def make_supervisor_node(deps: GraphDeps) -> Callable[[dict], dict]:
    """构造 supervisor 节点函数（规格 §8.10.1 行为五条）。

    Args:
        deps: 父图依赖（llm/guard/store/trace 经闭包调用；主管无工具，
        层级强制在代码层就是「deps.registry 不被本节点使用」）。

    Returns:
        supervisor 节点函数（state → 增量 dict）。
    """

    def supervisor(state: dict) -> dict:
        """主管：预算优先裁决 → 受限 JSON 派活决策 → 指令蒸馏。

        Args:
            state: 顶层图全局状态（读 task/reports/hops/usage）。

        Returns:
            增量 dict：next_agent/instruction/distilled/hops+1/usage/
            usage_by_agent/steps/step_idx；FINISH 路径改为 final_output
            且 hops 不增。

        Raises:
            LLMCallError: 由 call_json 内部重试耗尽时抛——Run 级兜底收敛。

        Side Effects:
            写 supervisor 里程碑步（steps 表 + 事件流）；发 llm_call 事件。
        """
        task = state["task"]
        hops: int = state.get("hops", 0)
        usage: Usage = state["usage"]

        # 1. 预算优先：耗尽直接 FINISH，不问 LLM（全局仲裁者优先于一切决策）
        exhausted, reason = deps.guard.is_exhausted(usage)
        if exhausted:
            step = _persist(deps, state, "FINISH", f"预算耗尽终止: {reason}")
            return _finish_update(
                f"预算耗尽终止: {reason}", step, usage, dict(state.get("usage_by_agent", {}))
            )

        # 2. 组提示词：任务 + 全部报告 + hops + 剩余预算（纯文本决策，tools=None）
        template = deps.settings.load_prompt("supervisor", fallback=_SUPERVISOR_FALLBACK_TEMPLATE)
        reports = state.get("reports", [])
        budget_summary = _budget_summary(deps, usage)
        prompt = (
            template.replace("{task}", task.to_prompt())
            .replace("{reports}", render_reports(reports))
            .replace("{hops}", str(hops))
            .replace("{budget_summary}", budget_summary)
        )

        # 3. 受限 JSON 决策；4. 解析失败/非法值 → 回退 FINISH（不重试到死）
        parsed, response = call_json(deps.llm, [Message(role="user", content=prompt)])
        usage_by_agent: dict[str, Usage] = dict(state.get("usage_by_agent", {}))
        if response is not None:
            usage = usage.add_tokens(response.prompt_tokens, response.completion_tokens, steps=0)
            deps.trace.emit(
                state.get("run_id", ""),
                "llm_call",
                {
                    "model": response.model,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                },
                agent="supervisor",
            )
            # supervisor 自身也是角色：token 记进分角色账单（AC16 各角色之和==全局）
            sup = usage_by_agent.get("supervisor") or Usage()
            usage_by_agent["supervisor"] = Usage(
                steps=sup.steps,
                prompt_tokens=sup.prompt_tokens + response.prompt_tokens,
                completion_tokens=sup.completion_tokens + response.completion_tokens,
                started_at=sup.started_at,
            )
        if parsed is None:
            step = _persist(deps, state, "FINISH", "主管决策解析失败，规则回退 FINISH")
            return _finish_update(
                "主管决策解析失败，保守收尾（FINISH 回退）", step, usage, usage_by_agent
            )
        next_agent = str(parsed.get("next_agent", "FINISH"))
        instruction = str(parsed.get("instruction", ""))
        if next_agent not in _ALLOWED_AGENTS:
            # 非法目标值视为垃圾输出：同样走 FINISH 回退，不猜最近邻
            step = _persist(deps, state, "FINISH", f"非法 next_agent={next_agent!r}，回退 FINISH")
            return _finish_update(
                f"主管输出非法目标 {next_agent!r}，保守收尾", step, usage, usage_by_agent
            )
        if next_agent == "FINISH":
            step = _persist(deps, state, "FINISH", instruction)
            return _finish_update(
                instruction or "主管选择结束任务", step, usage, usage_by_agent
            )

        # 5. instruction 必须自包含：把关键信息蒸馏进指令（子 Agent 看不到全量）
        distilled = distill_from_reports(reports)
        if distilled and distilled not in instruction:
            enriched = f"{instruction}\n[历史摘要] {distilled}"
        else:
            enriched = instruction
        step = _persist(deps, state, next_agent, enriched)
        return {
            "next_agent": next_agent,
            "instruction": enriched,
            "distilled": distilled,
            "hops": hops + 1,
            "usage": usage,
            "usage_by_agent": usage_by_agent,
            "steps": [step],
            "step_idx": step.idx,
        }

    return supervisor


def _finish_update(
    instruction: str, step: Step, usage: Usage, usage_by_agent: dict[str, Usage]
) -> dict:
    """构造 FINISH 路径的状态增量（终态文本 + hops 不增）。

    Args:
        instruction: 终态说明（预算耗尽原因或主管指令）。
        step: 已持久化的 supervisor 决策步。
        usage: 全局账本（含本次 LLM 用量）。
        usage_by_agent: 分角色账单（含 supervisor 自身）。

    Returns:
        next_agent=FINISH 的状态增量 dict。
    """
    return {
        "next_agent": "FINISH",
        "instruction": instruction,
        "final_output": instruction,
        "usage": usage,
        "usage_by_agent": usage_by_agent,
        "steps": [step],
        "step_idx": step.idx,
    }


def _persist(deps: GraphDeps, state: dict, next_agent: str, instruction: str) -> Step:
    """把 supervisor 的派活/终止决策落为一个轨迹步并双写（steps 表 + 事件流）。

    Args:
        deps: 图依赖。
        state: 当前状态。
        next_agent: 决策目标（locator/repairer/critic/FINISH）。
        instruction: 指令全文。

    Returns:
        已持久化的 Step（state="supervisor"，agent="supervisor"）。
    """
    from codefix.core.nodes import NODE_SUPERVISOR, persist_step

    step = Step(
        idx=state.get("step_idx", -1) + 1,
        state=NODE_SUPERVISOR,
        agent="supervisor",
        thought=f"派给 {next_agent}",
        observation=instruction[:1000],
    )
    persist_step(deps, state, step, agent="supervisor")
    return step


def _budget_summary(deps: GraphDeps, usage: Usage) -> str:
    """渲染剩余预算摘要（supervisor 提示词的 {budget_summary} 占位符）。

    Args:
        deps: 图依赖（读 settings.agent 预算上限）。
        usage: 全局预算账。

    Returns:
        多行文本：剩余步数 / 剩余 token / 剩余墙钟。
    """
    agent = deps.settings.agent
    import time

    elapsed = max(0, int(time.time() - usage.started_at))
    remaining_steps = max(0, agent.max_steps - usage.steps)
    remaining_tokens = max(0, agent.max_tokens - usage.total_tokens)
    remaining_seconds = max(0, agent.timeout_seconds - elapsed)
    return (
        f"- 剩余步数: {remaining_steps} / 上限 {agent.max_steps}\n"
        f"- 剩余 token: {remaining_tokens} / 上限 {agent.max_tokens}\n"
        f"- 剩余墙钟: {remaining_seconds}s / 上限 {agent.timeout_seconds}s"
    )


def route_after_supervisor(deps: GraphDeps) -> Callable[[dict], str]:
    """构造 supervisor 之后的顶层路由（规格 §8.10.1 route_after_supervisor）。

    FINISH / hops ≥ MAX_HOPS / 预算耗尽 → finalize；否则按 next_agent 进入
    对应子图节点。

    Args:
        deps: 图依赖（读 agents.supervisor_max_hops 与 Guard 预算判定）。

    Returns:
        路由函数 route(state) -> 节点名。
    """

    def route(state: dict) -> str:
        """防死循环三闸路由：显式 FINISH / hops 上限 / 预算耗尽 → finalize。

        Args:
            state: 全局状态（读 next_agent/hops/usage）。

        Returns:
            目标节点名：三闸任一命中 → finalize；否则按 next_agent 进子图。
        """
        from codefix.core.nodes import NODE_FINALIZE

        # 防死循环三闸：显式 FINISH、hops 上限、预算耗尽（AC14）
        if state.get("next_agent") == "FINISH":
            return NODE_FINALIZE
        if state.get("hops", 0) >= deps.settings.agents.supervisor_max_hops:
            return NODE_FINALIZE
        exhausted, _ = deps.guard.is_exhausted(state["usage"])
        if exhausted:
            return NODE_FINALIZE
        return str(state.get("next_agent", "FINISH"))

    return route
