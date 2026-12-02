"""原生工具包出口——集中导出全部 Tool 子类供 build_registry 装配。

架构位置：本模块属于 tools/native/ 实现层的包出口，上游是 tools/__init__.py
的 build_registry（唯一装配点）与 tests/（单元测试直接实例化各工具）；下游
依赖 tools/base_tool.py 的 BaseNativeTool 与 core/types.py 的 ToolResult。

依赖边界：允许依赖 base_tool / core.types / core.settings / 标准库；禁止
import codefix.sandbox（沙箱一律经构造函数注入）；禁止 store、context 等
业务模块反向依赖进来。

关键概念：
    - 「原生工具」：与 MCP 外部工具相对，指随进程内置、直接可用的 11 个
      工具：read_file / list_dir / search_code / write_file / apply_patch /
      run_command / run_tests / git_status / git_diff / git_restore / finish。
    - 「requires_approval 分级」：只读取证工具 False、写与执行类工具
      True——Guard 第 4 级据此决定是否走人工审批（规格 §8.8 第 5 条）。
    - 「注册键 = 工具名」：原生工具无命名空间，注册键即 name 属性值；
      与 MCP 工具的 "server.tool" 键天然隔离。
"""

from codefix.tools.native.apply_patch import ApplyPatchTool
from codefix.tools.native.finish import FinishTool
from codefix.tools.native.git_tools import GitDiffTool, GitRestoreTool, GitStatusTool
from codefix.tools.native.list_dir import ListDirTool
from codefix.tools.native.read_file import ReadFileTool
from codefix.tools.native.run_command import RunCommandTool
from codefix.tools.native.run_tests import RunTestsTool
from codefix.tools.native.search_code import SearchCodeTool
from codefix.tools.native.write_file import WriteFileTool

__all__ = [
    "ApplyPatchTool",
    "FinishTool",
    "GitDiffTool",
    "GitRestoreTool",
    "GitStatusTool",
    "ListDirTool",
    "ReadFileTool",
    "RunCommandTool",
    "RunTestsTool",
    "SearchCodeTool",
    "WriteFileTool",
]
