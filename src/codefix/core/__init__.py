"""core 包：领域契约（types/state/settings）+ 图编排（graph/nodes/runner/agents）。

架构位置：本包是编排层；上游是 cli/dashboard/eval（它们只调
AgentRunner 与 RunStore），下游是 llm/tools/context/memory/store/hitl/
sandbox 各基础设施包（全部经 GraphDeps 注入，不在模块级反向耦合）。

依赖边界：types.py / state.py / settings.py 是全项目的契约锚点，
graph/nodes/runner/guard/planner/reflector/parsing 只消费它们与注入的
依赖；core 不得 import cli/ 或 dashboard/（分层红线）。

关键概念：
    - 「唯一契约」：跨模块传值一律走 core/types.py 的数据类，字段语义
      在 dataclass docstring 里一言堂，防止各模块私造同名结构。
    - 「GraphDeps 注入」：LLM/工具注册表/Guard/存储等外部依赖收敛在
      GraphDeps，节点函数保持纯「state in → 增量 out」，可脱离 LangGraph
      直接单测。
"""
