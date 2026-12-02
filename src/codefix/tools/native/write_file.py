"""write_file 工具——整文件写入并自动生成 diff（规格 §8.3）。

架构位置：本模块属于 tools/native/ 写类工具层，上游是 build_registry 装配、
Guard（requires_approval=True → 人工审批）与测试文件保护（§8.8 第 3 条，
auto 模式写 test_*.py 会被 DENY——主防线在 Guard），下游依赖 base_tool 的
路径兜底、core/types 的 ToolResult。

依赖边界：允许依赖标准库（difflib / pathlib）与 codefix.tools.base_tool /
codefix.core.types；禁止 import codefix.sandbox（写文件在 Agent 进程内直接
完成——路径已 Guard+工具层双重校验）；禁止依赖 store（diff 经 meta 交给
上游落库，本模块不落库）。

关键概念：
    - 「写前 diff」：写之前先用旧内容算 unified diff 存 meta["diff"]——
      补丁记录（patches 表）、critic 审查与 Dashboard Diff 页都消费它；
      先算后写保证 diff 与磁盘状态严格一致。
    - 「上下文 3 行」：difflib.unified_diff 的 n=3 与规格 §8.3 apply_patch
      的匹配约定对齐——write_file 与 apply_patch 产出的 diff 形状一致。
"""

from __future__ import annotations

import difflib
from typing import Any

from codefix.core.types import ToolResult
from codefix.tools.base_tool import BaseNativeTool, PathEscapeError

# unified diff 上下文行数：3 行与 apply_patch 的上下文匹配约定一致（规格 §8.3）
_DIFF_CONTEXT_LINES = 3


class WriteFileTool(BaseNativeTool):
    """整文件写入（危险操作，需人工审批），写前自动生成与旧内容的 diff。

    职责一句话：Agent 的兜底改写手段——优先级低于 apply_patch（规格 §10.2
    行为准则 1），用于新建文件或小文件整体重写。
    关键属性：name='write_file'；requires_approval=True（Guard 第 4 级判
    NEED_APPROVAL）；参数 path 与 content（均必填字符串）。
    生命周期：build_registry 按任务仓库实例化，随 Run 存活，跨仓库不可复用。
    并发与可变状态：无内部状态；每次 run 独立读写。
    """

    name = "write_file"
    description = "整文件写入（需审批）；写前自动生成 diff 存 meta；优先用 apply_patch。"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对仓库根的目标文件路径"},
            "content": {"type": "string", "description": "完整的文件新内容"},
        },
        "required": ["path", "content"],
    }
    requires_approval = True

    def run(self, **kwargs: Any) -> ToolResult:
        """写文件并把新旧 unified diff 附进 meta。

        一段话总述：execute 节点（Guard ALLOW + 审批通过后）调入本方法；
        流程为「读旧 → 算 diff → 写盘 → 返回」，diff 在写盘前算好保证一致。

        Args:
            path: 目标文件（相对仓库根；新文件允许，父目录不存在会一并创建）。
            content: 新内容全文（原样写入，不做换行规范化——规范化会破坏
                Agent 对文件的真实认知）。

        Returns:
            ok=True：meta 含 diff（与旧内容的 unified diff，新文件则全部是
            新增行）/ path / chars（字符数）。ok=False：路径越界 / 参数缺失。

        Raises:
            无（可预期失败转 ok=False；意外 IO 异常由 registry.execute 兜底）。

        Side Effects:
            在仓库内创建/覆盖目标文件；可能创建父目录。不经过沙箱（见
            模块 docstring 的路径双重校验说明）。

        Example:
            >>> tool = WriteFileTool(repo_root, sandbox, settings)  # doctest 不可运行
            >>> tool.run(path="new.py", content="x = 1\n").ok
            True
        """
        path = kwargs.get("path")
        content = kwargs.get("content")
        # 参数前置校验：content 允许空串（清空文件是合法意图），只查类型
        if not isinstance(path, str) or not path:
            return ToolResult(ok=False, error="参数 path 缺失或不是字符串")
        if not isinstance(content, str):
            return ToolResult(ok=False, error="参数 content 必须是字符串")
        # 路径兜底：越界（../ 穿越、仓库外）在这里被拦下
        try:
            target = self._resolve(path)
        except PathEscapeError as exc:
            return self._escape_result(exc)
        rel = self._rel(target)
        # 读旧内容：errors=replace 与 read_file 同策略，坏字节文件也能算 diff
        if target.exists():
            try:
                old_lines = target.read_text(encoding="utf-8", errors="replace").splitlines(
                    keepends=True
                )
            except OSError as exc:
                # 旧内容读不出（目录/权限）：写入只会造成不可回滚的破坏，先报错
                return ToolResult(ok=False, error=f"读取旧内容失败，已拒绝写入: {exc}")
        else:
            # 新文件：旧内容按空处理，diff 将呈现为纯新增
            old_lines = []
        # keepends 保留行尾：diff 输出与原文件行结构逐字节对齐
        new_lines = content.splitlines(keepends=True)
        # 写前生成 diff（规格 §8.3「写前生成与旧内容的 unified diff」）：
        # 此时磁盘还是旧状态，diff 与 meta 记录严格一致
        diff_text = "".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=_DIFF_CONTEXT_LINES,
            )
        )
        # 新建文件允许带出父目录（修复任务可能新增模块）；已存在时 no-op
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        # 内容未变的提示：空 diff 是合法结果，但明说比让 Agent 猜好
        note = "" if diff_text else "（内容与旧文件一致，diff 为空）"
        return ToolResult(
            ok=True,
            output=f"已写入 {rel}，{len(content)} 字符{note}",
            meta={"diff": diff_text, "path": rel, "chars": len(content)},
        )
