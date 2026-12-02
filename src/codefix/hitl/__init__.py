"""HITL 子包入口：审批门与 LangGraph 桥接的统一再导出。

架构位置：上游是 core/runner（捕获 `__interrupt__` 后调 Gate 决策）与
core/nodes 的 approval 节点（无 Checkpointer 时同步问 Gate）；下游只有
hitl/approval.py 一个实现模块与 core/types.py 的数据模型。

依赖边界：允许依赖 core/types.py；禁止依赖 store/（StoreGate 走 resolver
回调，由 runner 注入查库逻辑，规避 hitl↔store 循环依赖）与 LangGraph
（桥接适配器只做数据转换，框架耦合留在 runner 侧）。

关键概念：
    - 「审批门（Gate）」与「interrupt 桥接」的完整机制说明见
      hitl/approval.py 的模块 docstring；本入口只做再导出，不新增逻辑，
      保证调用方 `from codefix.hitl import ...` 的导入面稳定。
"""

from .approval import (
    ApprovalGate,
    AutoApproveGate,
    CLIPromptGate,
    LangGraphApprovalAdapter,
    StoreGate,
)

__all__ = [
    "ApprovalGate",
    "AutoApproveGate",
    "CLIPromptGate",
    "LangGraphApprovalAdapter",
    "StoreGate",
]
