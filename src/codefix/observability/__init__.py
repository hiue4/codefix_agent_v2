"""可观测层包入口：统一导出 get_logger / log_event。

架构位置：本模块（observability/__init__.py）是可观测层的门面，上游是全
项目所有需要打日志的模块（统一 `from codefix.observability import
get_logger, log_event`）；下游只有同包的 logger.py 实现与进程 stderr 流
（规格 §13.2：日志写 stderr，stdout 留给 CLI 结果）。

依赖边界：允许依赖标准库 logging；禁止依赖本项目任何业务模块（可观测层
处于依赖链最底端，被人人依赖、不依赖任何人）。

关键概念：
    - 「门面导出」：__all__ 固定对外两件套——get_logger（取配置好的
      logger）与 log_event（结构化 key=value 事件输出）；实现细节留在
      logger.py，上游零感知。
"""

from codefix.observability.logger import get_logger, log_event

__all__ = ["get_logger", "log_event"]
