"""WorkingMemory：单次 Run 内的短期工作记忆（规格 §8.5 第 1 条）。

架构位置：本模块属于 memory/ 记忆层。上游是 core/nodes.py（reflect / record
等节点读写实例的各字段）；下游无——纯数据容器，不调用任何其它模块。

依赖边界：仅依赖标准库 dataclasses 与 core/types.py 的 Plan；禁止依赖
store/、context/（记忆层不反向耦合上下文层，跨 Run 持久化归 EpisodicMemory）。

关键概念：
    - 「短期记忆」：只活在一次 Run 的生命周期内（进程内存），Run 结束即丢；
      它存的是「本轮推理正在用的东西」，与落库的 steps 表（审计/回放用）
      职责不同——后者是持久轨迹，前者是工作台。
    - 「working_set」：当前 Run 已确认相关的文件集合（仓库相对正斜杠路径，
      与 ContextBundle.files 键同形态）；diagnose 产出初值，后续轮次经
      expand_working_set / 符号图扩展增补。用 set 是因为「是否已在内」的
      成员判断高频；需要顺序时用 ContextBundle.files 的键序。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from codefix.core.types import Plan


@dataclass
class WorkingMemory:
    """单次 Run 的短期记忆容器（进程内、不持久化）。

    关键属性（单位与默认值）：
        plan: 当前生效的修复计划（core/types.Plan 实例）；未规划时为 None
            （react 模式恒为 None——它没有 plan 节点）。默认 None。
        working_set: 已确认相关文件的集合（仓库相对正斜杠路径）；默认空集。
        last_test_output: 最近一次测试命令的输出（已由沙箱截断）；
            默认空串。字符串单位为字符，长度 ≤ agent.max_output_chars。
        failure_history: 历次失败尝试的一行摘要列表（append-only，供反思
            节点防「重复同样失败尝试」）；默认空列表。

    生命周期：每次 Run 由 AgentRunner 创建一个全新实例，Run 结束随图状态
    一起丢弃；不持久化（持久化归 EpisodicMemory 与 RunStore）。

    并发与可变状态：全部字段可变；LangGraph 节点串行执行（规格 §1.3 排除
    子 Agent 并行），单线程使用约定下不加锁。
    """

    plan: Plan | None = None
    working_set: set[str] = field(default_factory=set)
    last_test_output: str = ""
    failure_history: list[str] = field(default_factory=list)
