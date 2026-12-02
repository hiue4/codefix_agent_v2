"""LangGraph 全局图状态定义（规格 §7.5）。

架构位置：本模块位于编排层（core/），上游是 core/graph.py 与 core/agents/
（它们把状态字段名绑到图节点），下游是所有节点函数（读写这些字段）。
被 core/nodes.py、core/agents/* 消费；不依赖 store/ 与 cli/。

依赖边界：允许依赖 langgraph（operator.add 归约器）与 core/types.py；
禁止依赖 llm/、tools/、store/ 等实现模块——节点函数只经 GraphDeps 拿依赖。

关键概念：
    - 「归约器（reducer）」：LangGraph 中多个节点写同一状态字段时的合并
      策略。Annotated[list[X], operator.add] 表示「追加合并」而不是「整体
      覆盖」：子图返回的 messages 增量会自动 append 到父状态已有列表上。
      （langgraph 1.x 已不再从 langgraph.graph 导出 add，标准写法就是
      operator.add。）凡未标 add 的字段都是「后写覆盖」语义，因此单值字段
      （如 current_tool_call）每轮需由 record 节点显式清空。
    - 「下划线键陷阱」：LangGraph 会把下划线前缀的状态键当私有通道丢弃
      （实测 get_state 的 values 里直接消失）。规格 §7.5 原文命名的
      _last_elapsed_ms / _result 因此去掉下划线前缀改名为
      last_elapsed_ms / run_result，语义与规格完全一致。
    - 「父 ↔ 子状态映射」：multiagent 模式下子图使用 AgentInnerState（独立
      TypedDict），父图在派活节点构造它、在收活节点把 report/用量映射回
      AgentState——两套状态靠显式映射函数衔接，不靠共享引用。
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from codefix.core.types import (
    AgentReport,
    ContextBundle,
    GuardDecision,
    Message,
    Plan,
    Reflection,
    Step,
    Task,
    ToolCall,
    Usage,
)


class AgentState(TypedDict, total=False):
    """LangGraph StateGraph 全局状态（顶层图，三种模式共用）。

    设计约定：total=False 允许节点函数只返回「增量 dict」——LangGraph 会把
    增量按归约器合并进全局状态，未提及的字段保持不变；这使每个节点只对
    自己改的字段负责。

    Attributes:
        task: 待修复任务（diagnose 前由 AgentRunner 写入，全程只读）。
        run_id: Run 唯一 id，同时是 LangGraph thread_id 与落库主键。
        mode: react | plan_execute | multiagent。
        context: 初诊产出的无 RAG 上下文包（multiagent 下三子图共享同一份）。
        plan: Planner 产出（plan_execute / multiagent replan 用）。
        messages: 对话消息流（add 追加合并）。
        steps: 轨迹步（add 追加合并；steps 表每行一条）。
        pending_tool_calls: decide 产出的待执行调用（当前仅取第一个）。
        current_tool_call: 本轮待执行调用；record 节点清空以防下轮误用。
        guard_decision: guard 节点结论；DENY/审批拒绝都会转成错误观察。
        approval_decision: approval 节点结论（True=批准执行）。
        last_observation: 最近一次工具观察文本（反思与下轮 decide 共用）。
        last_test_ok: 最近一次 run_tests 是否通过（成功判定的唯一裁判）。
        reflection: reflect 节点结论。
        usage: 全局预算账（multiagent 下跨子图汇总）。
        usage_by_agent: 分角色账（收尾并入 RunResult）。
        step_idx: 已落库的最大步号（子图与父图共用同一序列）。
        done: Run 是否已完成（finish 被调用或测试通过）。
        status: Run 终态（RunStatus 字符串值）。
        final_output: 收尾文本。
        patches: 补丁列表 {"file","diff"}（add 追加合并）。
        error: Run 级错误信息。
        reports: 各子 Agent 的结构化报告（add 追加合并）。
        next_agent: supervisor 决策：locator|repairer|critic|FINISH。
        instruction: supervisor 给下一个子 Agent 的指令。
        distilled: supervisor 蒸馏的历史摘要（随指令下发）。
        critic_approved: 最近一次 critic 是否裁决 approve。
        hops: supervisor 已派活次数（防死循环上限计数）。
        last_thought: decide 无工具调用时模型的文本表达（操作性字段）。
        last_elapsed_ms: execute 最近一次工具耗时，record 取走（操作性字段）。
        last_tool_ok: execute 最近一次工具成败，record 取走（操作性字段）。
        run_result: finalize 产出的 RunResult，Runner 提取落库（操作性字段）。
    """

    task: Task
    run_id: str
    mode: str
    context: ContextBundle
    plan: Plan
    messages: Annotated[list[Message], operator.add]
    steps: Annotated[list[Step], operator.add]
    pending_tool_calls: list[ToolCall]
    current_tool_call: ToolCall | None
    guard_decision: GuardDecision | None
    approval_decision: bool
    last_observation: str
    last_test_ok: bool
    reflection: Reflection | None
    usage: Usage
    usage_by_agent: dict[str, Usage]
    step_idx: int
    done: bool
    status: str
    final_output: str
    patches: Annotated[list[dict], operator.add]
    error: str
    # ── multiagent 模式字段 ──
    reports: Annotated[list[AgentReport], operator.add]
    next_agent: str
    instruction: str
    distilled: str
    critic_approved: bool
    hops: int
    # ── 节点间传递的操作性字段（不落库） ──
    last_thought: str
    last_elapsed_ms: int
    last_tool_ok: bool
    run_result: object
    force_tool_call: ToolCall | None  # 结构闸注入的强制调用（不经过 LLM 意愿）


class AgentInnerState(TypedDict, total=False):
    """子 Agent 子图的内部状态。

    父图派活时由 supervisor 节点从 AgentState 构造；子图 END 后由
    「report 节点产出的增量」映射回父状态（reports / usage_by_agent / last_test_ok）。

    与 AgentState 的关系：字段刻意更小——子 Agent 看不到父图的 plan / steps /
    reports 全量（信息由主管裁剪，规格 §4.3 第 4 条），只看 instruction +
    distilled + 初诊 context。

    Attributes:
        task: 待修复任务（父图原样带入）。
        role: 当前角色名（locator|repairer|critic）。
        instruction: supervisor 蒸馏后的指令（自包含）。
        context: 与父图共享同一份初诊上下文。
        distilled: supervisor 提供的历史摘要（不是全量历史）。
        run_id / step_idx: 落库共用父 Run 的 id 与步号序列。
        inner_steps: 已消耗的 decide 次数。
        inner_budget: decide 次数上限（来自 settings.agents.inner_steps[role]）。
        messages: 本子图内的对话流（add 追加合并，父图不感知）。
        current_tool_call / guard_decision / approval_decision / last_observation:
            与 AgentState 同名同义，仅作用域限于本子图。
        last_test_ok: 本子图内最近一次测试结果（repairer 收尾时映射回父图）。
        usage: 本子图内累计（收尾时并入父 usage_by_agent）。
        report: report 节点产出的 AgentReport。
        steps: 本子图内的轨迹步（add 合并；report 蒸馏用）。
        patches: repairer 的补丁证据（add 合并）。
        last_thought: decide 无调用时的模型文本。
        last_elapsed_ms: execute 工具耗时（record 取走）。
        last_tool_ok: execute 工具成败（record 取走）。
        usage_at_start: role_init 拍的用量快照（report 算本角色增量用）。
    """

    task: Task
    role: str
    instruction: str
    context: ContextBundle
    distilled: str
    run_id: str
    step_idx: int
    inner_steps: int
    inner_budget: int
    messages: Annotated[list[Message], operator.add]
    current_tool_call: ToolCall | None
    pending_tool_calls: list[ToolCall]
    guard_decision: GuardDecision | None
    approval_decision: bool
    last_observation: str
    last_test_ok: bool
    usage: Usage
    report: AgentReport | None
    report_blocked: bool  # 结构闸标记：repairer 有补丁未验证被拒收报告（防虚报）
    force_tool_call: ToolCall | None  # 结构闸注入的强制验证调用（测试即奖励的结构化落实）
    steps: Annotated[list[Step], operator.add]
    patches: Annotated[list[dict], operator.add]
    last_thought: str
    last_elapsed_ms: int
    last_tool_ok: bool
    usage_at_start: Usage


def initial_state(task: Task, *, run_id: str, mode: str) -> AgentState:
    """构造一次 Run 的初始全局状态。

    Args:
        task: 待修复任务。
        run_id: 新生成的 Run id（同时是 thread_id）。
        mode: 运行模式字符串（AgentMode 的值）。

    Returns:
        只含「第一个节点（diagnose）之前就必须存在」的字段；其余字段由各
        节点按需写入——LangGraph 的 total=False 语义允许增量更新。

    Example:
        >>> st = initial_state(task, run_id="run-x", mode="react")  # doctest: +SKIP
    """
    state: AgentState = {
        "task": task,
        "run_id": run_id,
        "mode": mode,
        "messages": [],
        "steps": [],
        "patches": [],
        "reports": [],
        "usage": Usage(),
        "usage_by_agent": {},
        "step_idx": -1,
        "done": False,
        "status": "",
        "final_output": "",
        "last_observation": "",
        "last_test_ok": False,
        "hops": 0,
        "error": "",
    }
    return state
