"""存储层包入口：统一导出 RunStore / TraceStore / build_checkpointer。

架构位置：本模块（store/__init__.py）属于存储层（store/）的门面，上游是
core/runner.py、hitl/approval.py、cli/main.py、dashboard/app.py——它们统一
`from codefix.store import RunStore, TraceStore, build_checkpointer` 取用，
不必感知包内文件划分；下游是同包的 run_store / trace_store / checkpointer
三个实现模块。

依赖边界：允许依赖标准库与 core/types.py 数据模型；禁止被 core/types.py
反向依赖（那会形成环）；本包不依赖 llm/、tools/ 等任何业务模块。

关键概念：
    - 「门面导出」：__all__ 显式列出对外名字，包内部实现文件改名时只要
      门面签名不变，上游零改动；外部禁止 from codefix.store.run_store
      深入引用（lint 时易于发现越界引用）。
    - 「双轨存储」：RunStore（SQLite 关系表：人读摘要 + 审批状态）与
      TraceStore（JSONL 事件流：回放源）互为冗余、互不依赖——任一轨损坏
      另一轨仍可降级服务（规格 §13.2 的降级路径即建立在此分离上）。
"""

from codefix.store.checkpointer import build_checkpointer
from codefix.store.run_store import RunStore
from codefix.store.trace_store import TraceStore

__all__ = ["RunStore", "TraceStore", "build_checkpointer"]
