"""子 Agent 子图工厂：内层循环 + report 蒸馏 + 父子状态映射（规格 §8.10.2/§8.10.5）。

架构位置：本模块位于 core/agents/ 包，上游是 build_multi_graph（为三个角色各
装配一个子图并包装成顶层节点）；下游复用 core/nodes.py 的 decide/guard/
approval/execute/record 实现（对 AgentInnerState 操作）与 agents/roles.py 的
角色注册表。

依赖边界：允许依赖 core/nodes.py、core/agents/roles.py、core/agents/reports.py、
core/parsing.py、core/state.py（AgentInnerState）；禁止依赖 store/ 具体实现
（持久化经 deps 注入）与 cli/。

关键概念：
    - 「子图复用单图节点」：decide/guard/approval/execute/record 是同一批
      函数，只是绑定了「角色化 deps」——registry 换成 build_role_registry
      的视图，Locator 因此从源头拿不到 write_file（AC13）。
    - 「包装节点 + 显式状态映射」：顶层图的 locator/repairer/critic 节点是
      包装函数：构造 AgentInnerState → subgraph.invoke(inner, config) →
      把 report/用量/测试状态映射回 AgentState（规格 §8.10.5）。config
      原样透传是关键——它让子图内的 interrupt() 传播到顶层流，人工审批后
      用 Command(resume=...) 能从子图检查点恢复（§8.9，已实测验证）。
    - 「预算是全局仲裁者」：包装节点把父图的全局用量「种」进内层账本，
      内层 Guard 因此看得到跨子图累计量，任一维度耗尽立即停止内层循环。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from codefix.core.agents.reports import (
    enforce_report_consistency,
    fallback_report,
    validate_report,
)
from codefix.core.agents.roles import build_role_registry
from codefix.core.nodes import (
    NODE_APPROVAL,
    NODE_DECIDE,
    NODE_EXECUTE,
    NODE_GUARD,
    NODE_RECORD,
    NODE_REPORT,
    GraphDeps,
    make_approval_node,
    make_execute_node,
    make_guard_node,
    make_record_node,
    persist_step,
)
from codefix.core.parsing import call_json
from codefix.core.state import AgentInnerState
from codefix.core.types import (
    AgentReport,
    ContextBundle,
    GuardDecision,
    Message,
    Step,
    ToolCall,
    Usage,
)

if TYPE_CHECKING:
    from codefix.core.types import Task


# 各角色 report 节点的内层轨迹渲染预算（字符）：报告要的是结论不是原文
_TRAJECTORY_MAX_CHARS = 4000
# report 提示词的附加段：驱动模型按报告契约输出
_REPORT_SUFFIX = "\n\n# 现在请输出你的最终报告（严格按上方报告契约的 JSON 格式，不要任何额外文字）"


def build_agent_subgraph(
    deps: GraphDeps, role: str, *, checkpointer: Any = None
) -> CompiledStateGraph:
    """按角色构造内层循环子图（规格 §8.10.2 结构图）。

    结构：START → decide → guard ─┬→ approval → execute → record → route_inner
                                    ├→ execute ─────────→ record → route_inner
                                    └→ record(DENY) ───────────→ route_inner
        route_inner：inner_steps ≥ inner_budget 或完成 → report → END；否则 → decide
        decide 无工具调用 → report（子 Agent 自认为已达成职责）。

    Args:
        deps: 父图依赖（共享 store/trace/llm；registry 会被角色视图替换）。
        role: locator | repairer | critic。
        checkpointer: 父图的 Checkpointer（子图必须挂同一个，interrupt 才能
            挂起恢复；None 时审批走同步问询）。

    Returns:
        已编译的角色子图；参数化差异全部来自配置与角色矩阵：
        registry=角色工具视图、inner_budget=agents.inner_steps[role]、
        decide/report 提示词=config/prompts/<role>.txt。
    """
    # 角色化 deps：只换 registry（其余依赖与父图同一实例，用量与事件同源）
    role_deps = deps.clone_with_registry(build_role_registry(base=deps.registry, role=role))
    inner_budget = int(deps.settings.agents.inner_steps.get(role, 4))

    builder = StateGraph(AgentInnerState)

    # decide：复用单图实现 + 内层步数计数（每 decide 一次消耗 1 步）
    shared_decide = make_decide_with_budget(role_deps)

    def guard_decision_route(state: dict) -> str:
        """内层 guard 路由：与单图 route_after_guard 同语义。

        Args:
            state: 子图内部状态（读 guard_decision）。

        Returns:
            目标节点名：ALLOW→execute｜NEED_APPROVAL→approval｜DENY→record。
        """
        decision: GuardDecision | None = state.get("guard_decision")
        if decision is None or decision.allowed:
            return NODE_EXECUTE
        if decision.needs_approval:
            return NODE_APPROVAL
        return NODE_RECORD

    def approval_route(state: dict) -> str:
        """内层审批路由：批准执行、拒绝落库转观察。

        Args:
            state: 子图内部状态（读 approval_decision）。

        Returns:
            目标节点名：批准→execute；拒绝→record（写错误观察）。
        """
        return NODE_EXECUTE if state.get("approval_decision", False) else NODE_RECORD

    def route_inner(state: dict) -> str:
        """内层收尾路由：pending 队列优先排空；步数耗尽或达成职责 → report。

        Args:
            state: 子图内部状态（读 pending_tool_calls/inner_steps/last_test_ok）。

        Returns:
            目标节点名：模型上轮的多余调用还在队列 → decide（出队执行，
            不花 LLM 调用）；inner_steps ≥ inner_budget 或 repairer 测试
            通过 → report；否则 decide 继续内层循环。
        """
        # 队列未空：先排空（与单图 route_after_record 的 pending 分支同语义）
        if state.get("pending_tool_calls"):
            return NODE_DECIDE
        # 步数维度：达到该角色的单次派活上限即强制收尾（防内层死循环）
        if state.get("inner_steps", 0) >= inner_budget:
            return NODE_REPORT
        # repairer 测试已通过：职责达成，立即报告（省预算）
        if role == "repairer" and state.get("last_test_ok", False):
            return NODE_REPORT
        # 测试通过但还没轮到 repairer 报告：让 decide 继续或自行报告
        return NODE_DECIDE

    def decide_route(state: dict) -> str:
        """decide 后路由：有调用 → guard；无调用（自认完成）→ report。

        Args:
            state: 子图内部状态（读 current_tool_call）。

        Returns:
            目标节点名：有工具调用→guard；无调用→report（触发报告契约）。
        """
        return NODE_GUARD if state.get("current_tool_call") is not None else NODE_REPORT

    def route_after_report(state: dict) -> str:
        """report 后路由：报告已产出 → END；被结构闸拦截 → 回 decide 补验证。

        Args:
            state: 子图内部状态（读 report/report_blocked）。

        Returns:
            目标节点名：report 非 None → END（正常收尾）；被拦截 →
            NODE_DECIDE（强制验证注入；顺序判据自我闭合——验证执行后
            「最新测试 > 最新写」自然不再拦截，无需预算条件防循环；全局
            预算耗尽时闸门本就放行，不会到达此分支）。
        """
        if state.get("report") is not None:
            return END
        if state.get("report_blocked"):
            return NODE_DECIDE
        return END

    builder.add_node(NODE_DECIDE, shared_decide)
    builder.add_node(NODE_GUARD, make_guard_node(role_deps))
    builder.add_node(NODE_APPROVAL, make_approval_node(role_deps))
    builder.add_node(NODE_EXECUTE, make_execute_node(role_deps))
    builder.add_node(NODE_RECORD, make_record_node(role_deps))
    builder.add_node(NODE_REPORT, make_report_node(role_deps, role))

    builder.add_edge(START, NODE_DECIDE)
    builder.add_conditional_edges(
        NODE_DECIDE, decide_route, {NODE_GUARD: NODE_GUARD, NODE_REPORT: NODE_REPORT}
    )
    builder.add_conditional_edges(
        NODE_GUARD,
        guard_decision_route,
        {NODE_APPROVAL: NODE_APPROVAL, NODE_EXECUTE: NODE_EXECUTE, NODE_RECORD: NODE_RECORD},
    )
    builder.add_conditional_edges(
        NODE_APPROVAL, approval_route, {NODE_EXECUTE: NODE_EXECUTE, NODE_RECORD: NODE_RECORD}
    )
    builder.add_edge(NODE_EXECUTE, NODE_RECORD)
    builder.add_conditional_edges(
        NODE_RECORD,
        route_inner,
        {NODE_DECIDE: NODE_DECIDE, NODE_REPORT: NODE_REPORT},
    )
    # report 不再是死终点：结构闸拦截（有补丁未验证）时打回 decide 循环
    builder.add_conditional_edges(
        NODE_REPORT,
        route_after_report,
        {NODE_DECIDE: NODE_DECIDE, END: END},
    )
    return builder.compile(checkpointer=checkpointer)


def make_decide_with_budget(deps: GraphDeps) -> Callable[[dict], dict]:
    """构造带内层步数计数的 decide（复用单图 decide + inner_steps 增量）。

    Args:
        deps: 角色化图依赖（registry 已按角色裁剪）。

    Returns:
        已包事件发射的内层 decide 节点函数。
    """
    from codefix.core.nodes import make_decide_node, make_node_wrapper

    shared = make_decide_node(deps)

    def decide_inner(state: dict) -> dict:
        """内层 decide：复用单图实现并叠加 inner_steps 计数。

        Args:
            state: 子图内部状态。

        Returns:
            单图 decide 的全部增量 + inner_steps+1（无论是否产出调用都计数）。

        Side Effects:
            同单图 decide（LLM 调用与事件发射）。
        """
        update = shared(state)
        # 每次 decide（无论是否产出工具调用）都消耗 1 次内层步数预算
        update["inner_steps"] = state.get("inner_steps", 0) + 1
        return update

    return make_node_wrapper(NODE_DECIDE, deps, decide_inner)


def make_report_node(deps: GraphDeps, role: str) -> Callable[[dict], dict]:
    """构造 report 节点：把内层轨迹蒸馏为 AgentReport（规格 §5.2 report 行）。

    调 LLM 一次按 §10.5 报告契约输出 JSON；解析失败回退 fallback_report
    （status=failed；repairer 的 test_passed 回退 False——宁可失败不虚报）。
    另含两道防虚报防线：入口结构闸（repairer 有补丁未验证 → 拒收打回，
    **按步骤顺序判据**——最新写 > 最新测试即强制补测，预算耗尽也不例外）
    与出口一致性对账（声明与轨迹对不上 → 降级并注明）。

    Args:
        deps: 角色化图依赖（结构闸判全局预算耗尽用 guard）。
        role: 角色名（决定报告契约与回退默认值）。

    Returns:
        已包事件发射的 report 节点函数。
    """
    from codefix.core.nodes import make_node_wrapper

    def report(state: dict) -> dict:
        """报告：把内层轨迹蒸馏为结构化 AgentReport 并交回父图。

        Args:
            state: 子图内部状态（读 task/instruction/distilled/context/steps）。

        Returns:
            增量 dict：report（AgentReport）/usage/steps/step_idx。

        Raises:
            LLMCallError: 由 call_json 内部重试耗尽时抛——子图外层不再捕获，
                由 Run 级兜底（§14）收敛。

        Side Effects:
            发 agent_report 事件；写 report 里程碑步（steps 表 + 事件流）。
        """
        task: Task = state["task"]
        # 结构闸（防偷懒收尾 + 强制验证，v2 顺序判据）：repairer 已有成功的
        # 写调用、且**最近一次写之后从未跑过测试** → 拒收报告并强制注入
        # run_tests。实测教训（run-a6565d8af110）：模型先跑测试（补丁前，
        # buggy 版失败）→ 打上正确补丁 → 剩余预算全部浪费在重复读 → 预算
        # 耗尽交报告 → v1 的「inner_steps < inner_budget 才拦截」放行 →
        # **正确补丁从未被验证**。v2 改用步骤顺序判据：只要「最新写 > 最新
        # 测试」就强制补测——补丁后没测过，预算耗尽也不例外；测试真正执行
        # 后顺序自然反转、判据自我闭合，无需预算条件防死循环。唯一放行
        # 例外：全局预算耗尽（Guard 会拒掉强制注入的 run_tests，拦截无意义）。
        if role == "repairer":
            steps = state.get("steps", [])
            write_idxs = [
                s.idx for s in steps
                if getattr(s, "tool", "") in ("apply_patch", "write_file")
                and getattr(s, "ok", True)
            ]
            test_idxs = [s.idx for s in steps if getattr(s, "tool", "") == "run_tests"]
            if write_idxs and not state.get("last_test_ok", False):
                last_write = max(write_idxs)
                last_test = max(test_idxs) if test_idxs else -1
                exhausted, _ = deps.guard.is_exhausted(state["usage"])
                if last_write > last_test and not exhausted:
                    return {
                        "last_observation": (
                            "[结构闸] 你已修改了文件，但补丁之后尚未跑过测试——"
                            "现在强制执行 run_tests 验证，通过后才能交报告"
                        ),
                        "report_blocked": True,
                        "force_tool_call": ToolCall(
                            id="forced-verify", name="run_tests", arguments={}
                        ),
                    }
        template = deps.settings.load_prompt(role, fallback="")
        prompt = (
            template.replace("{task}", task.to_prompt())
            .replace("{instruction}", state.get("instruction", ""))
            .replace("{distilled}", state.get("distilled", ""))
            .replace("{context}", _context_text(state))
        )
        # 附加内层轨迹摘要 + 报告驱动指令：报告要结论 + 证据，不要原文复述
        prompt = prompt + "\n\n# 你的内层执行轨迹（供写报告引用）\n" + _render_trajectory(
            state.get("steps", [])
        ) + _REPORT_SUFFIX
        parsed, response = call_json(deps.llm, [Message(role="user", content=prompt)])
        usage: Usage = state["usage"]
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
                agent=role,
            )
        if parsed is None:
            # 解析失败回退：status=failed，data 按角色默认值（§10.6）
            result = fallback_report(role)
        else:
            raw_status = str(parsed.get("status", "ok"))
            status = raw_status if raw_status in ("ok", "failed") else "failed"
            result = AgentReport(
                agent=role,
                status=status,
                summary=str(parsed.get("summary", "")),
                data=validate_report(role, parsed.get("data")),
                evidence=str(parsed.get("evidence", "")),
            )
        # 一致性对账（虚报治理）：repairer 的补丁/测试声明与内层真实执行
        # 对账——对不上的一律降级并写明原因（两轮评估 multiagent 失败的
        # 主因：报告声称已修，轨迹里连一个写工具步都没有）。
        corrected, note = enforce_report_consistency(
            role, result.data, state.get("steps", []), bool(state.get("last_test_ok", False))
        )
        if note:
            result.data = corrected
            result.status = "failed"
            result.summary = f"{result.summary}｜{note}"
        # agent_report 事件：子图收尾时发出（§13.1 事件表）
        deps.trace.emit(
            state.get("run_id", ""), "agent_report", result.to_dict(), agent=role
        )
        step = Step(
            idx=state.get("step_idx", -1) + 1,
            state=NODE_REPORT,
            agent=role,
            thought=result.summary[:500],
            observation=str(result.data),
        )
        persist_step(deps, state, step, agent=role)
        return {
            "report": result,
            "usage": usage,
            "steps": [step],
            "step_idx": step.idx,
        }

    return make_node_wrapper(NODE_REPORT, deps, report)


def _context_text(state: dict) -> str:
    """渲染内层可见的初诊上下文（与父图共享同一份）。

    Args:
        state: 子图内部状态（读 context 通道）。

    Returns:
        上下文文本（截 8000 字符防提示词膨胀）；无上下文时占位提示。
    """
    context: ContextBundle | None = state.get("context")
    if context is None:
        return "（无初诊上下文）"
    return context.to_prompt()[:8000]


def _render_trajectory(steps: list[Step]) -> str:
    """把内层轨迹渲染为紧凑摘要行（report 提示词附加段）。

    Args:
        steps: 本子图内的全部轨迹步。

    Returns:
        工具步摘要行序列（#idx tool(args) → ok/FAILED: 观察截 300 字符），
        总长截 _TRAJECTORY_MAX_CHARS；无工具调用时给占位文本。
    """
    lines: list[str] = []
    for step in steps:
        # 只渲染工具步：report 关心「做了什么、结果如何」
        if not step.tool:
            continue
        ok_text = "ok" if step.ok else "FAILED"
        observation = step.observation[:300]
        lines.append(f"#{step.idx} {step.tool}({step.args}) → {ok_text}: {observation}")
    text = "\n".join(lines) or "（无工具调用）"
    return text[:_TRAJECTORY_MAX_CHARS]


# ── 顶层图的包装节点：显式父子状态映射（规格 §8.10.5） ──────────────────────


def make_role_node(deps: GraphDeps, role: str, subgraph: CompiledStateGraph) -> Callable:
    """构造顶层图的角色节点：构造内层状态 → 驱动子图 → 映射回父状态。

    Args:
        deps: 父图依赖（读 settings 与全局 Guard）。
        role: 角色名。
        subgraph: build_agent_subgraph 的编译产物（已挂同一 Checkpointer）。

    Returns:
        (state, config) 双参节点函数——config 必须原样透传给 subgraph.invoke，
        这是子图内 interrupt 传播与 resume 的机制前提（§8.9）。
        注意 config 参数的注解必须是 RunnableConfig：langgraph 按注解识别
        「需要注入 config 的节点」，注成 dict 会导致只传 state 一个参数。
    """
    from langchain_core.runnables import RunnableConfig

    def role_node(state: dict, config: RunnableConfig) -> dict:
        """角色节点：派活构造内层状态、驱动子图、映射回父状态（§8.10.5）。

        Args:
            state: 顶层图全局状态（读 task/instruction/usage/usage_by_agent）。
            config: LangGraph 运行配置——必须原样透传给 subgraph.invoke，
                子图内 interrupt 才能传播到顶层流并支持 resume（§8.9）。

        Returns:
            父状态增量：usage（全局账续记）/usage_by_agent（分角色账）/
            reports（add 合并）/patches/steps/step_idx；repairer 附
            last_test_ok；critic 附 critic_approved。

        Side Effects:
            子图执行期间真实调工具；其内部已双写 steps 表与事件流。
        """
        task: Task = state["task"]
        # 派活（父 → 子）：从 AgentState 构造 AgentInnerState
        base_usage: Usage = state["usage"]
        inner_input: dict = {
            "task": task,
            "role": role,
            "instruction": state.get("instruction", ""),
            "distilled": state.get("distilled", ""),
            "context": state.get("context", ContextBundle()),
            "run_id": state.get("run_id", ""),
            "step_idx": state.get("step_idx", -1),
            "inner_steps": 0,
            "inner_budget": int(deps.settings.agents.inner_steps.get(role, 4)),
            "messages": [],
            "steps": [],
            "patches": [],
            "current_tool_call": None,
            "last_observation": state.get("instruction", ""),
            "last_test_ok": False,
            # 预算全局仲裁：把父图累计量「种」进内层账本——内层 Guard 因此
            # 看得到跨子图汇总，任一维度耗尽立即终止内层循环（§4.3 第 5 条）
            "usage": Usage(
                steps=base_usage.steps,
                prompt_tokens=base_usage.prompt_tokens,
                completion_tokens=base_usage.completion_tokens,
                started_at=base_usage.started_at,
                elapsed_ms=base_usage.elapsed_ms,
            ),
        }
        # config 原样透传：子图共享父线程档案（thread_id=run_id），interrupt
        # 传播到顶层流、人工决策后从子图检查点恢复（§8.9；实测验证过）
        out: dict = subgraph.invoke(inner_input, config)

        # 收活（子 → 父）：report / 用量分账 / 测试状态 / 轨迹步号序列
        out_usage: Usage = out.get("usage", inner_input["usage"])
        update: dict = {
            "usage": out_usage,  # 全局账 = 派活前账本 + 本轮内层增量（同账续记）
            "steps": out.get("steps", []),
            "step_idx": out.get("step_idx", state.get("step_idx", -1)),
            "patches": out.get("patches", []),
        }
        # 分角色账单：本角色历史账 + 本轮内层增量（同角色多次派活累加）
        usage_by_agent: dict[str, Usage] = dict(state.get("usage_by_agent", {}))
        prev: Usage = usage_by_agent.get(role) or Usage()
        usage_by_agent[role] = Usage(
            steps=prev.steps + (out_usage.steps - base_usage.steps),
            prompt_tokens=prev.prompt_tokens + (out_usage.prompt_tokens - base_usage.prompt_tokens),
            completion_tokens=prev.completion_tokens
            + (out_usage.completion_tokens - base_usage.completion_tokens),
            started_at=base_usage.started_at,
        )
        update["usage_by_agent"] = usage_by_agent

        # repairer 更新全局测试状态（成功判定的唯一权威来源仍是测试）
        if role == "repairer":
            update["last_test_ok"] = bool(out.get("last_test_ok", False))
        # critic 更新裁决标志（finalize 的成功判定叠加条件，§8.10.4）
        if role == "critic":
            report: AgentReport | None = out.get("report")
            verdict = (report.data.get("verdict", "reject") if report else "reject")
            update["critic_approved"] = verdict == "approve"
        # 报告交回：reports 通道是 add 归约器，由 LangGraph 追加进父状态
        if out.get("report") is not None:
            update["reports"] = [out["report"]]
        return update

    role_node.__name__ = f"{role}_node"
    return role_node
