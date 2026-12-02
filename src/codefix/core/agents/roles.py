"""角色定义与角色工具矩阵（规格 §8.2）——multiagent 权限隔离的实现。

架构位置：本模块位于 core/agents/ 包，上游是 subagent.py（build_role_registry
构造角色化注册表视图）与 cli/dashboard（展示角色矩阵）；下游是 tools/registry.py
的 ToolRegistry 类。

依赖边界：允许依赖 tools/registry.py（构造视图）；禁止依赖 store/、llm/。

关键概念：
    - 「权限隔离靠不给工具」：不是「先给全量工具再在运行时拦截」，而是按
      角色构造只含该角色工具的注册表——locator 从源头拿不到 write_file，
      它的 LLM 提示里根本不会出现这个工具的 schema，越权在「可见性」层
      就被杜绝（比先给再拦干净，规格 §4.3 第 3 条）。
    - 「注册表视图」：build_role_registry 复用 base 注册表里的同一批 Tool
      实例构造新注册表——工具执行仍统一走 ToolRegistry.execute，Guard +
      审批 + 沙箱约束一条不缺。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from codefix.tools.registry import ToolRegistry

# 角色工具矩阵（规格 §8.2 原文）：supervisor 无工具——想干活必须派人。
# 这是「层级强制」的结构性表达：主管即使想自己读文件也没有 read_file。
ROLE_TOOLS: dict[str, list[str]] = {
    "supervisor": [],  # 主管无工具：层级强制体现
    "locator": ["read_file", "list_dir", "search_code", "git_status", "git_diff", "run_tests"],
    "repairer": [
        "read_file",
        "search_code",
        "apply_patch",
        "write_file",
        "run_tests",
        "git_diff",
        "git_restore",
        "run_command",
    ],
    "critic": ["read_file", "git_diff", "git_status", "search_code"],
}


def build_role_registry(*, base: ToolRegistry, role: str) -> ToolRegistry:
    """按角色构造只含该角色工具的注册表视图。

    Args:
        base: 全量注册表（AgentRunner._prepare_for_task 构造）。
        role: 角色名（locator | repairer | critic）。

    Returns:
        新的 ToolRegistry，只注册 ROLE_TOOLS[role] 里列出的工具实例；角色
        未在矩阵中定义（含 supervisor）时返回空注册表。

    Side Effects:
        无（只读 base；新建的视图注册表与 base 共享同一批 Tool 实例）。
    """
    from codefix.tools.registry import ToolRegistry

    view = ToolRegistry()
    for name in ROLE_TOOLS.get(role, []):
        # base 里缺失的工具（如 git 不可用时仍会注册，只是执行报错）跳过而非
        # 抛错：角色视图宁可少一个工具也不让装配失败炸掉整个 Run
        try:
            tool = base.get(name)
        except KeyError:
            continue
        view.register(tool)
    return view
