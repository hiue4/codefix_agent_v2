"""Planner：修复计划生成器（规格 §8.7，提示词 §10.1）。

架构位置：本模块位于 core/ 编排层，上游是 plan 节点（plan_execute 模式与
multiagent 的 replan 路径调用本类）；下游是 BaseLLM 协议与
core/parsing.py 的结构化解析。不依赖图结构。

依赖边界：允许依赖 core/types.py、core/settings.py、core/parsing.py 与
BaseLLM 协议；禁止依赖 tools/store/sandbox。

关键概念：
    - 「解析失败回退」：LLM 输出无法解析时回退单步内置计划（§10.6），
      保证 plan 节点永远能产出可用的 Plan，不中断 Run。
    - 「last_response 记账」：token 用量挂在实例属性上由节点读取记账，
      避免 plan() 签名被记账信息污染。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from codefix.core.parsing import call_json
from codefix.core.settings import Settings
from codefix.core.types import ChatResponse, ContextBundle, Message, Plan, Task

if TYPE_CHECKING:
    from codefix.llm.base_llm import BaseLLM

# §10.6 planner 回退计划：单步、永远可执行（先跑测试再顺着 traceback 改）
_FALLBACK_STEPS = ["复跑测试定位失败，逐个检查 traceback 目标文件后打最小补丁"]
_FALLBACK_RATIONALE = "规则回退：规划输出无法解析，退化为最小行动策略"


class Planner:
    """修复计划生成器。

    关键属性：
        settings: 配置引用（加载提示词模板用）。
        last_response: 最近一次 LLM 调用的响应（plan 节点读它记账 token）；
            回退路径无响应时为 None。

    生命周期：由 AgentRunner.create 构造，Run 内复用；无跨调用可变状态
    （除 last_response 记账槽），线程安全。
    """

    def __init__(self, llm: BaseLLM, settings: Settings) -> None:
        """初始化规划器。

        Args:
            llm: 满足 BaseLLM 协议的客户端。
            settings: 全量配置（提示词从 config/prompts/planner.txt 加载）。

        Returns:
            无（构造器）。
        """
        self.llm = llm
        self.settings = settings
        self.last_response: ChatResponse | None = None

    def plan(self, task: Task, context: ContextBundle) -> Plan:
        """基于任务与初诊上下文生成修复计划。

        Args:
            task: 待修复任务。
            context: 无 RAG 上下文包（traceback 栈帧 + AST 大纲）。

        Returns:
            Plan；LLM 输出不可解析时按 §10.6 回退单步计划，绝不抛错中断 Run。

        Side Effects:
            写 self.last_response（记账用）。

        Raises:
            LLMCallError: 仅在 LLM 调用层重试耗尽时抛——由 plan 节点转
                错误 Observation。
        """
        template = self.settings.load_prompt("planner", fallback=_INLINE_TEMPLATE)
        # planner.txt 内含 JSON 花括号示例（双写 {{}}），必须用 safe_replace 而不是 str.format
        prompt = template.replace("{task}", task.to_prompt()).replace(
            "{context}", context.to_prompt()
        )
        messages = [Message(role="user", content=prompt)]
        parsed, response = call_json(self.llm, messages)
        self.last_response = response

        # 解析失败 → §10.6 内置规则回退：单步计划，保证流程不中断
        if parsed is None:
            return Plan(steps=list(_FALLBACK_STEPS), rationale=_FALLBACK_RATIONALE)

        steps_raw = parsed.get("steps", [])
        steps = [str(s) for s in steps_raw if str(s).strip()] if isinstance(
            steps_raw, list
        ) else []
        # 步骤全空同样视为无效输出，走回退——空计划会让后续节点无所适从
        if not steps:
            return Plan(steps=list(_FALLBACK_STEPS), rationale=_FALLBACK_RATIONALE)
        rationale = str(parsed.get("rationale", ""))
        return Plan(steps=steps, rationale=rationale)


# 内置提示词模板：config/prompts/planner.txt 缺失时的兜底（与 §10.1 同义，精简版）
_INLINE_TEMPLATE = """你是 CodeFix Agent 的规划器。基于代码上下文制定最小化修复计划。

# 任务信息
{task}

# 代码上下文
{context}

# 输出格式（严格 JSON）
{{"steps": ["步骤1", "步骤2"], "rationale": "根因假设与依据"}}"""
