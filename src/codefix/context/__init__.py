"""context 包出口：无 RAG 上下文构建的全部公开接口（规格 §8.4）。

架构位置：本包属于上下文构建层（规格 §4.1 分层图的 ContextManager 一格）。
上游是 core/nodes.py 的 diagnose 节点与 AgentRunner（构造时注入
test_runner）；下游只依赖 core/types.py 与 core/settings.py 两个契约层。
模块间只经 core/types.py 的数据模型交互（规格 §16.3）。

依赖边界：包内模块仅依赖标准库与 core/ 契约层；禁止依赖 store/（架构
红线，规格 §16.3）、llm/、tools/、sandbox/——上下文构建是纯读操作，
测试执行经注入的 test_runner 完成，沙箱约束在注入方闭环。

关键概念：
    - 「无 RAG 红线」（规格 §1.3）：代码上下文全部来自 traceback 栈帧 +
      AST 仓库大纲 + import 符号图三种**结构性信号**；任何 embedding /
      向量 / 语义相似度计算都不得出现——找「相关文件」只靠结构耦合推导。
    - 「依赖注入的 test_runner」：ContextManager 不自己跑测试，而是接收
      Runner 注入的可调用（内部经 registry.execute("run_tests") 走沙箱），
      保证白名单/超时/输出截断约束不经由本包旁路。
"""

from codefix.context.manager import ContextManager
from codefix.context.repo_map import build_repo_map
from codefix.context.symbol_graph import build_symbol_graph, expand_from
from codefix.context.traceback_parser import TracebackInfo, parse_traceback

__all__ = [
    "ContextManager",
    "TracebackInfo",
    "build_repo_map",
    "build_symbol_graph",
    "expand_from",
    "parse_traceback",
]
