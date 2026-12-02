"""Reflector：反思器（规格 §8.7，提示词 §10.3）。

架构位置：本模块位于 core/ 编排层，上游是 reflect 节点（单 Agent 模式）；
下游是 BaseLLM 协议与 core/parsing.py。反思结论决定路由：replan / 继续 /
收尾。

依赖边界：允许依赖 core/types.py、core/settings.py、core/parsing.py 与
BaseLLM 协议；禁止依赖 tools/store/sandbox。

关键概念：
    - 「should_replan 语义」：仅当当前计划明显失效（方向错误、需要换思路、
      连续无进展）时为 True——route 会把它送到 plan 节点重规划；否则回到
      decide 继续按计划执行。
    - 「解析失败回退」：§10.6 规则——analysis 固定文案、next_action 继续验证、
      should_replan=False（保守：不因解析失败而轻易推翻计划）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from codefix.core.parsing import call_json
from codefix.core.settings import Settings
from codefix.core.types import ChatResponse, Message, Reflection, Step, Task

if TYPE_CHECKING:
    from codefix.llm.base_llm import BaseLLM

_FALLBACK_ANALYSIS = "规则回退：测试未通过"
_FALLBACK_NEXT_ACTION = "继续用 run_tests 验证"
_HISTORY_MAX_CHARS = 6000  # 历史渲染预算（字符）：防 reflect 提示词失控膨胀


class Reflector:
    """反思器：分析观察 → 决定 replan / 继续 / 收尾。

    关键属性：
        settings: 配置引用（加载提示词与截断预算）。
        last_response: 最近一次 LLM 响应（reflect 节点记账 token 用）。

    生命周期：由 AgentRunner.create 构造，Run 内复用；除记账槽外无可变
    状态，线程安全。
    """

    def __init__(self, llm: BaseLLM, settings: Settings) -> None:
        """初始化反思器。

        Args:
            llm: 满足 BaseLLM 协议的客户端。
            settings: 全量配置（提示词 config/prompts/reflector.txt）。

        Returns:
            无（构造器）。
        """
        self.llm = llm
        self.settings = settings
        self.last_response: ChatResponse | None = None

    def reflect(self, task: Task, history: list[Step], observation: str) -> Reflection:
        """对最近一次工具执行与测试结果做反思。

        Args:
            task: 待修复任务。
            history: 截至当前的轨迹步（内部只渲染最近若干步并做长度预算）。
            observation: 最近一次工具观察文本。

        Returns:
            Reflection；LLM 输出不可解析时按 §10.6 回退（should_replan=False，
            next_action=继续验证），绝不抛错中断 Run。

        Side Effects:
            写 self.last_response（记账用）。

        Raises:
            LLMCallError: 仅在调用层重试耗尽时抛——由 reflect 节点转错误
                Observation。
        """
        template = self.settings.load_prompt("reflector", fallback=_INLINE_TEMPLATE)
        history_text = _render_history(history)
        prompt = (
            template.replace("{task}", task.to_prompt())
            .replace("{history}", history_text)
            .replace("{observation}", observation[-3000:])
        )
        messages = [Message(role="user", content=prompt)]
        parsed, response = call_json(self.llm, messages)
        self.last_response = response

        # 解析失败 → §10.6 规则回退：保守继续，不轻易 replan
        if parsed is None:
            return Reflection(
                analysis=_FALLBACK_ANALYSIS,
                next_action=_FALLBACK_NEXT_ACTION,
                should_replan=False,
            )
        should_replan = bool(parsed.get("should_replan", False))
        # 非 bool 类型（如字符串 "false"）统一收敛为布尔，防止路由判断踩坑
        if isinstance(parsed.get("should_replan"), str):
            should_replan = parsed["should_replan"].strip().lower() in ("true", "1", "yes")
        return Reflection(
            analysis=str(parsed.get("analysis", "")),
            next_action=str(parsed.get("next_action", "")),
            should_replan=should_replan,
        )


def _render_history(history: list[Step]) -> str:
    """把轨迹步渲染为紧凑历史文本（reflect 提示词用）。

    Args:
        history: 全部轨迹步。

    Returns:
        形如 `#0 [execute] read_file → ok: 文件内容摘要` 的行序列；只保留
        最近 8 步并做总长预算（老步骤对反思的边际价值极低）。
    """
    # 只取最近 8 步：反思关注「刚才发生了什么」而非全量考古
    recent = history[-8:]
    lines: list[str] = []
    for step in recent:
        head = f"#{step.idx} [{step.state}]"
        if step.tool:
            head += f" {step.tool}"
        ok_text = "ok" if step.ok else "FAILED"
        observation = step.observation[:300]
        lines.append(f"{head} → {ok_text}: {observation}")
    text = "\n".join(lines)
    # 总长预算：超出时从头截断保留最近部分（老内容先丢）
    if len(text) > _HISTORY_MAX_CHARS:
        text = "...\n" + text[-_HISTORY_MAX_CHARS:]
    return text


# 内置提示词模板：reflector.txt 缺失时的兜底（与 §10.3 同义，精简版）
_INLINE_TEMPLATE = """你是 CodeFix Agent 的反思器。分析最近一次执行与测试结果，给出下一步意图。

# 任务信息
{task}

# 执行历史（最近若干步）
{history}

# 最近一次观察结果
{observation}

# 输出格式（严格 JSON）
{{"analysis": "对结果的分析", "next_action": "下一步具体意图", "should_replan": false}}"""
