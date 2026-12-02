"""tools/ 模块入口——build_registry 工厂与关键契约再导出（规格 §8.2）。

架构位置：本模块属于 tools/ 包的装配层，上游是 core/runner.py 的
AgentRunner._prepare_for_task（按任务仓库调用本工厂）、core/agents/roles.py
（基于产出注册表做角色过滤）与 CLI/Dashboard 的 Overview 展示；下游是
registry.py（ToolRegistry）、native/（11 个原生工具）与 base_tool.py
（Tool 抽象与沙箱鸭子协议）。

依赖边界：允许依赖标准库与 codefix.core.settings、codefix.tools.base_tool /
registry / native；禁止 import codefix.sandbox（沙箱由调用方创建后经参数
注入——集成层负责接上 create_sandbox）；禁止依赖 LangGraph / LangChain。

关键概念：
    - 「build_registry 装配点」：AgentRunner 每个任务重建一套工具——工具
      实例持有仓库绝对路径与注入沙箱，跨仓库不可复用；重建而不是缓存，
      是多任务（eval 跑 30 个仓库）正确性的根基。
    - 「注册顺序即 schemas 顺序」：下面的实例列表顺序决定 decide 节点提示
      词里工具的出现顺序——保持稳定让轨迹可复现、提示词 diff 可比较。
    - 「只认鸭子类型」：sandbox 参数注解为 Any（真实类型是
      codefix.sandbox.Sandbox，天然满足 base_tool.SandboxLike 协议）；本包
      运行时对沙箱实现的依赖是零 import。
"""

from __future__ import annotations

from typing import Any

from codefix.core.settings import Settings
from codefix.tools.base_tool import Tool, to_langchain_tool
from codefix.tools.native import (
    ApplyPatchTool,
    FinishTool,
    GitDiffTool,
    GitRestoreTool,
    GitStatusTool,
    ListDirTool,
    ReadFileTool,
    RunCommandTool,
    RunTestsTool,
    SearchCodeTool,
    WriteFileTool,
)
from codefix.tools.registry import ToolRegistry

__all__ = ["FinishTool", "Tool", "ToolRegistry", "build_registry", "to_langchain_tool"]


def build_registry(
    *,
    repo_root: str,
    sandbox: Any,
    settings: Settings,
    test_command: str,
) -> ToolRegistry:
    """实例化并注册全部原生工具，返回可执行注册表。

    一段话总述：AgentRunner 每个任务的装配入口——把仓库根、沙箱、配置、
    测试命令四样依赖灌进 11 个工具实例并登记成册。

    Args:
        repo_root: 任务仓库根目录（AgentRunner 从 Task.repo_path 传入；
            各工具内部 resolve 成绝对路径并以此为路径安全锚）。
        sandbox: 沙箱实例（鸭子类型，见 base_tool.SandboxLike；集成层注入
            codefix.sandbox.create_sandbox(...) 的产物，测试注入假实现）。
        settings: 全量配置（工具消费 agent.max_output_chars 与
            sandbox.command_timeout_seconds）。
        test_command: 任务定义的测试命令（仅传给 run_tests 作缺省命令；
            来自 Task.test_command）。

    Returns:
        已注册 11 个原生工具的 ToolRegistry；注册顺序即 schemas() 输出顺序
        （见模块 docstring「注册顺序即 schemas 顺序」）。

    Raises:
        ValueError: 工具名冲突（装配 bug，见 registry.register）；正常情况
        不会发生——各原生工具 name 互不相同且无命名空间。

    Side Effects:
        仅创建内存对象；不触碰文件系统（工具执行时才有副作用）。

    Example:
        无（见 tests/ 的 registry 集成用例）。
    """
    registry = ToolRegistry()
    # 实例列表顺序 = 注册顺序 = schemas() 顺序（见模块 docstring 的稳定性理由）。
    # read/list/search 只读三件套在前——所有角色的工具矩阵都含它们。
    tools: list[Tool] = [
        ReadFileTool(repo_root, sandbox, settings),
        ListDirTool(repo_root, sandbox, settings),
        SearchCodeTool(repo_root, sandbox, settings),
        # 写类工具居中：都 requires_approval=True，Guard 第 4 级判 NEED_APPROVAL
        WriteFileTool(repo_root, sandbox, settings),
        ApplyPatchTool(repo_root, sandbox, settings),
        # 执行类：唯一经沙箱起进程的两件套（run_tests 只读取证故免审批）
        RunCommandTool(repo_root, sandbox, settings),
        RunTestsTool(repo_root, sandbox, settings, test_command),
        # git 三件套：status/diff 只读，restore 不可逆需审批
        GitStatusTool(repo_root, sandbox, settings),
        GitDiffTool(repo_root, sandbox, settings),
        GitRestoreTool(repo_root, sandbox, settings),
        # 控制流收尾：只收 settings（与其它工具构造风格统一，见 FinishTool）
        FinishTool(settings),
    ]
    # 循环注册：registry.register 自带重名防线（见其 Raises 说明）
    for tool in tools:
        registry.register(tool)
    return registry
