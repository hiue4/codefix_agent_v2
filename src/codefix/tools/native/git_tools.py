"""git 三件套工具——status / diff / restore（规格 §8.3）。

架构位置：本模块属于 tools/native/ 仓库协作工具层，上游是 build_registry
装配与 Guard（git_restore 需人工审批；status/diff 属只读取证），下游依赖注入
的 SandboxLike 沙箱——git 一律经 sandbox.run 执行（与真实沙箱隔离策略一致：
Agent 进程不直接起 git 子进程）。

依赖边界：允许依赖标准库与 codefix.tools.base_tool / codefix.core.types；
禁止 subprocess.run 裸跑 git（统一走沙箱）；禁止 import codefix.sandbox
（鸭子类型注入）；禁止依赖 store（输出交给观察流）。

关键概念：
    - 「porcelain 机器格式」：git status --porcelain 输出稳定可解析（人读的
      长格式会随 git 版本与 locale 变化），LLM 消费同样无歧义。
    - 「restore 用 checkout --」：规格指定 `git checkout -- <path>` 回滚
      工作区改动（旧但通用的写法，git restore 需要 2.23+，基准仓库环境
      不保证）。
    - 「路径引号包裹」：过滤参数拼进命令行前统一双引号包裹并拒绝内嵌
      引号/空字节——双引号在 POSIX sh 与 Windows cmd 下都可引用含空格
      路径；拒绝转义而不是实现转义，是命令注入的最保守防线。
"""

from __future__ import annotations

from typing import Any

from codefix.core.types import ToolResult
from codefix.tools.base_tool import BaseNativeTool, CommandResultLike, PathEscapeError


def _quote_git_path(rel: str) -> str:
    """把仓库内相对路径包成双引号形式供 git 命令行使用。

    一段话总述：三个 git 工具拼装路径过滤参数的唯一出口——先拒绝危险
    字符再包裹，防命令注入（Guard 之外的工具层兜底）。

    Args:
        rel: 相对仓库根的正斜杠路径（来自 base_tool._rel，已在仓库内）。

    Returns:
        形如 "src/calc.py"（含双引号）的命令行片段。

    Raises:
        ValueError: 路径含双引号或空字节——仓库内合法路径几乎不会包含
        它们，真出现了更可能是注入尝试，直接拒绝而非转义。

    Side Effects:
        无。

    Example:
        >>> _quote_git_path("src/a b.py")
        '"src/a b.py"'
    """
    # 拒绝而非转义：见 Raises 说明的保守防线
    if '"' in rel or "\0" in rel:
        raise ValueError(f"路径含非法字符（引号/空字节），拒绝拼进命令行: {rel}")
    return f'"{rel}"'


def _git_error_result(result: CommandResultLike) -> ToolResult | None:
    """git 命令失败时构造友好错误结果；成功执行返回 None。

    一段话总述：三个 git 工具共用的失败判定——把「超时 / 非零退出码」翻译
    成人话（最常见的两种环境原因：目录不是 git 仓库、宿主没装 git），错误
    观察直接可读而不是裸退出码。

    Args:
        result: sandbox.run 的返回值（鸭子属性访问，见 CommandResultLike）。

    Returns:
        失败时返回 ok=False 的 ToolResult（meta 含 exit_code）；命令执行
        成功（退出码 0）返回 None，调用方继续正常路径。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        无（见各 git 工具 run 的调用处）。
    """
    # 超时优先判定：超时进程被杀后退出码不可信
    if bool(getattr(result, "timed_out", False)):
        return ToolResult(
            ok=False,
            error="git 命令执行超时",
            meta={"exit_code": getattr(result, "exit_code", None)},
        )
    exit_code: int | None = getattr(result, "exit_code", None)
    # exit_code 为 None（沙箱没能启动 git）或非零（不是仓库 / 没装 git / 路径
    # 不在索引内）——都归入「git 不可用」的友好错误
    if exit_code is None or exit_code != 0:
        blob = (getattr(result, "stderr", "") or "") + "\n" + (getattr(result, "stdout", "") or "")
        # 取首行作为提示：git 的报错关键句都在第一行
        first_line = blob.strip().splitlines()[0] if blob.strip() else "git 命令执行失败"
        return ToolResult(
            ok=False,
            error=f"git 不可用（可能非 git 仓库或未安装 git）: {first_line}",
            meta={"exit_code": exit_code},
        )
    return None


class GitStatusTool(BaseNativeTool):
    """查看工作区状态（git status --porcelain）。

    职责一句话：critic 审查「Agent 改了哪些文件」的取证入口。
    关键属性：name='git_status'；requires_approval=False（只读）；参数
    path（可选，限定查看某条路径）。
    生命周期：build_registry 按任务仓库实例化，随 Run 存活，跨仓库不可复用。
    并发与可变状态：无内部状态；每次 run 独立起 git 子进程。
    """

    name = "git_status"
    description = "查看仓库工作区状态（git status --porcelain 机器格式，可按路径过滤）。"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "可选项：限定查看的仓库内相对路径"},
        },
        "required": [],
    }
    requires_approval = False

    def run(self, **kwargs: Any) -> ToolResult:
        """跑 git status --porcelain 并转观察。

        一段话总述：execute 节点调入；路径越界兜底 → 拼装过滤参数 → 经沙箱
        执行 → 失败友好化。

        Args:
            path: 可选的路径过滤；resolve 后必须在仓库内。

        Returns:
            ok=True：porcelain 输出（或「工作区干净」的显式说明——空观察
            会让 Agent 误以为工具坏了）；meta 含 exit_code。
            ok=False：路径越界 / 含非法字符 / git 不可用（见 _git_error_result）。

        Raises:
            无（可预期失败转 ok=False；意外异常由 registry.execute 兜底）。

        Side Effects:
            经沙箱起 git 子进程（只读操作）。

        Example:
            >>> tool = GitStatusTool(repo_root, sandbox, settings)  # doctest 不可运行
            >>> tool.run().ok
            False
        """
        path = kwargs.get("path")
        # path 缺省看全仓库；显式传入时同样做越界兜底
        try:
            target = self._resolve(path) if isinstance(path, str) and path else self.repo_root
        except PathEscapeError as exc:
            return self._escape_result(exc)
        rel = self._rel(target)
        try:
            # 过滤拼装：仓库根本身（"."）不需要 -- 限定；子路径引号包裹（防
            # 空格/注入，见 _quote_git_path）
            filter_part = "" if rel == "." else f" -- {_quote_git_path(rel)}"
        except ValueError as exc:
            return ToolResult(ok=False, error=str(exc))
        # 经沙箱执行：超时缺省取配置（规格 §9，默认 120s）
        result = self.sandbox.run(
            f"git status --porcelain{filter_part}",
            cwd=str(self.repo_root),
            timeout=self.settings.sandbox.command_timeout_seconds,
        )
        # 失败友好化：非 git 仓库 / 没装 git → 可读错误而非裸退出码
        failure = _git_error_result(result)
        if failure is not None:
            return failure
        porcelain = getattr(result, "stdout", "")
        # 空输出 = 干净：显式说明比空观察友好（见 Returns）
        if not porcelain.strip():
            return ToolResult(
                ok=True,
                output="工作区干净（无未提交改动）",
                meta={"exit_code": getattr(result, "exit_code", None)},
            )
        return ToolResult(
            ok=True,
            output=self._truncate(porcelain),
            meta={"exit_code": getattr(result, "exit_code", None)},
        )


class GitDiffTool(BaseNativeTool):
    """查看工作区差异（git diff）。

    职责一句话：critic 审查补丁是否对根因、是否最小改动的核心输入。
    关键属性：name='git_diff'；requires_approval=False（只读）；参数
    path（可选，限定某文件）。
    生命周期：build_registry 按任务仓库实例化，随 Run 存活，跨仓库不可复用。
    并发与可变状态：无内部状态；每次 run 独立起 git 子进程。
    """

    name = "git_diff"
    description = "查看仓库未提交差异（git diff，可按路径过滤）；critic 审查补丁的输入。"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "可选项：限定查看的仓库内相对路径"},
        },
        "required": [],
    }
    requires_approval = False

    def run(self, **kwargs: Any) -> ToolResult:
        """跑 git diff 并转观察。

        一段话总述：execute 节点调入；与 GitStatusTool.run 同构——路径兜底 →
        过滤拼装 → 沙箱执行 → 失败友好化。

        Args:
            path: 可选的路径过滤；resolve 后必须在仓库内。

        Returns:
            ok=True：diff 文本（或「无未提交改动」的显式说明）；meta 含
            exit_code。ok=False：路径越界 / 含非法字符 / git 不可用。

        Raises:
            无（可预期失败转 ok=False；意外异常由 registry.execute 兜底）。

        Side Effects:
            经沙箱起 git 子进程（只读操作）。

        Example:
            >>> tool = GitDiffTool(repo_root, sandbox, settings)  # doctest 不可运行
            >>> tool.run().ok
            False
        """
        path = kwargs.get("path")
        # path 缺省看全仓库；显式传入时同样做越界兜底
        try:
            target = self._resolve(path) if isinstance(path, str) and path else self.repo_root
        except PathEscapeError as exc:
            return self._escape_result(exc)
        rel = self._rel(target)
        try:
            # 过滤拼装：与 git_status 同一策略（见 GitStatusTool.run 注释）
            filter_part = "" if rel == "." else f" -- {_quote_git_path(rel)}"
        except ValueError as exc:
            return ToolResult(ok=False, error=str(exc))
        # 经沙箱执行：git diff 默认只看未暂存改动，与「Agent 改了什么」的需求一致
        result = self.sandbox.run(
            f"git diff{filter_part}",
            cwd=str(self.repo_root),
            timeout=self.settings.sandbox.command_timeout_seconds,
        )
        # 失败友好化：非 git 仓库 / 没装 git → 可读错误
        failure = _git_error_result(result)
        if failure is not None:
            return failure
        diff_text = getattr(result, "stdout", "")
        # 空输出 = 无改动：显式说明（理由同 git_status）
        if not diff_text.strip():
            return ToolResult(
                ok=True,
                output="无未提交改动（git diff 为空）",
                meta={"exit_code": getattr(result, "exit_code", None)},
            )
        return ToolResult(
            ok=True,
            output=self._truncate(diff_text),
            meta={"exit_code": getattr(result, "exit_code", None)},
        )


class GitRestoreTool(BaseNativeTool):
    """回滚一个文件的未提交改动（git checkout -- path）。

    职责一句话：repairer 的「撤销重来」手段——上次补丁方向错了先回滚
    再换思路。
    关键属性：name='git_restore'；requires_approval=True（丢弃改动不可逆，
    Guard 第 4 级判 NEED_APPROVAL）；参数 path（必填）。
    生命周期：build_registry 按任务仓库实例化，随 Run 存活，跨仓库不可复用。
    并发与可变状态：无内部状态；每次 run 独立起 git 子进程。
    """

    name = "git_restore"
    description = "回滚一个文件的未提交改动（git checkout -- path；不可逆，需审批）。"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对仓库根的目标文件路径"},
        },
        "required": ["path"],
    }
    requires_approval = True

    def run(self, **kwargs: Any) -> ToolResult:
        """跑 git checkout -- path 并转观察。

        一段话总述：execute 节点（Guard ALLOW + 审批通过后）调入；路径必填
        且必须先经越界兜底与引号防护，再交沙箱执行。

        Args:
            path: 目标文件（相对仓库根，resolve 后必须在仓库内）。

        Returns:
            ok=True：output 确认回滚；meta 含 path 与 exit_code。
            ok=False：路径越界 / 含非法字符 / git 不可用 / 文件不在 git
            索引内（checkout 会非零退出，经 _git_error_result 友好化）。

        Raises:
            无（可预期失败转 ok=False；意外异常由 registry.execute 兜底）。

        Side Effects:
            经沙箱起 git 子进程；成功时丢弃该文件的未提交改动（不可逆）。

        Example:
            >>> tool = GitRestoreTool(repo_root, sandbox, settings)  # doctest 不可运行
            >>> tool.run(path="calc.py").ok
            False
        """
        path = kwargs.get("path")
        # path 必填：回滚「整个仓库」过于粗暴，强制单文件粒度
        if not isinstance(path, str) or not path:
            return ToolResult(ok=False, error="参数 path 缺失或不是字符串")
        try:
            target = self._resolve(path)
        except PathEscapeError as exc:
            return self._escape_result(exc)
        rel = self._rel(target)
        try:
            # 引号防护：见 _quote_git_path 的注入防线说明
            quoted = _quote_git_path(rel)
        except ValueError as exc:
            return ToolResult(ok=False, error=str(exc))
        # 经沙箱执行 git checkout --（规格指定写法，见模块 docstring）
        result = self.sandbox.run(
            f"git checkout -- {quoted}",
            cwd=str(self.repo_root),
            timeout=self.settings.sandbox.command_timeout_seconds,
        )
        # 失败友好化：非 git 仓库 / 路径不受 git 跟踪 → 可读错误
        failure = _git_error_result(result)
        if failure is not None:
            return failure
        return ToolResult(
            ok=True,
            output=f"已回滚 {rel} 的未提交改动",
            meta={"path": rel, "exit_code": getattr(result, "exit_code", None)},
        )
