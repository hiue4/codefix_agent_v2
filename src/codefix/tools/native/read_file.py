"""read_file 工具——读取仓库内文本文件（规格 §8.3）。

架构位置：本模块属于 tools/native/ 只读工具层，上游是 build_registry 装配
与 Guard（路径校验主防线，本层另有兜底），下游依赖 base_tool 的路径兜底与
截断、core/types 的 ToolResult。

依赖边界：允许依赖标准库与 codefix.tools.base_tool / codefix.core.types；
禁止 import codefix.sandbox（读文件在 Agent 进程内直接完成，不经沙箱——
路径已双重校验且读操作无副作用）；禁止依赖 store / context 等业务模块。

关键概念：
    - 「1 起始含端点行号」：start_line/end_line 按 1 起始、含端点约定（与
      traceback 帧行号、diff 头行号一致），是 Agent 圈定补丁上下文的依据。
    - 「errors=replace 读取」：坏字节替换为 U+FFFD 而不是抛错——疑似非
      utf-8 的文件也要能读出内容供诊断，读失败本身就是一条有用的观察。
    - 「不加行号前缀」：输出是文件原文——Agent 要把读到的行直接抄进
      apply_patch 的上下文行，任何前缀都会污染匹配。
"""

from __future__ import annotations

from typing import Any

from codefix.core.types import ToolResult
from codefix.tools.base_tool import BaseNativeTool, PathEscapeError


class ReadFileTool(BaseNativeTool):
    """读取仓库内一个文本文件的内容，可选行号范围。

    职责一句话：Agent「先读后改」工作流（规格 §10.2 行为准则 2）的第一步，
    也是 critic 审查改动文件的取证入口。
    关键属性：name='read_file'；requires_approval=False（纯只读）；三个参数
    path（必填）/ start_line / end_line（可选，1 起始含端点）。
    生命周期：build_registry 按任务仓库实例化，随 Run 存活，跨仓库不可复用。
    并发与可变状态：无内部状态；单次 run 完整读出文件后即返回。
    """

    name = "read_file"
    description = "读取仓库内一个文本文件的内容，可选行号范围（1 起始、含端点）；输出为文件原文。"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对仓库根的文件路径"},
            "start_line": {"type": "integer", "description": "起始行号（1 起始，含）；缺省从头读"},
            "end_line": {"type": "integer", "description": "结束行号（含）；缺省读到文件尾"},
        },
        "required": ["path"],
    }
    requires_approval = False

    def run(self, **kwargs: Any) -> ToolResult:
        """读文件并返回（可能截断的）内容。

        一段话总述：execute 节点经 ToolRegistry.execute 调入；把参数校验、
        路径兜底、行号范围裁剪、截断四步串成一次只读操作。

        Args:
            path: 目标文件路径（相对仓库根；resolve 后必须在仓库内）。
            start_line: 起始行号（1 起始含端点）；缺省 1；超出文件总行数
                直接报错而非返回空——空读会让 Agent 误以为文件为空。
            end_line: 结束行号（含）；缺省读到文件尾；超出总行数钳到尾。

        Returns:
            ok=True：output 为所选行原文（不带行号前缀，见模块 docstring）；
            meta 含 path / total_lines / start_line / end_line 四键。
            ok=False：路径越界 / 文件不存在 / 行号非法，error 给可读原因。

        Raises:
            无（一切可预期失败转 ok=False；意外异常由 registry.execute 兜底）。

        Side Effects:
            只读目标文件；无任何写操作。

        Example:
            >>> tool = ReadFileTool(repo_root, sandbox, settings)  # doctest 不可运行
            >>> tool.run(path="calc.py").ok
            True
        """
        path = kwargs.get("path")
        # 参数前置校验：给 LLM 返回可读错误而不是 TypeError 堆栈
        if not isinstance(path, str) or not path:
            return ToolResult(ok=False, error="参数 path 缺失或不是字符串")
        start_line = kwargs.get("start_line")
        end_line = kwargs.get("end_line")
        # 行号类型校验：bool 是 int 子类，需显式排除（LLM 偶发传 true）
        for label, value in (("start_line", start_line), ("end_line", end_line)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                return ToolResult(ok=False, error=f"参数 {label} 必须是整数（1 起始）")
        # 路径兜底：越界（../ 穿越、仓库外绝对路径）在这里被拦下
        try:
            target = self._resolve(path)
        except PathEscapeError as exc:
            return self._escape_result(exc)
        try:
            # errors=replace：坏字节不出错（见模块 docstring），保证可读性优先
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            # 文件不存在 / 是目录 / 无权限：统一转可读错误观察，不炸 Run
            return ToolResult(ok=False, error=f"读取失败: {exc}")
        lines = text.splitlines()
        total = len(lines)
        # 缺省范围：整个文件；显式钳制保证 start/end 落在合法区间
        start = max(start_line if start_line is not None else 1, 1)
        end = end_line if end_line is not None else total
        # 起点超出总行数：报错优于空读（见 Args 说明）
        if total > 0 and start > total:
            return ToolResult(ok=False, error=f"start_line={start} 超出文件总行数 {total}")
        # 空文件 + 显式起点 > 1：同样属于「读了个寂寞」，明确报错
        if total == 0 and start > 1:
            return ToolResult(ok=False, error="文件为空，start_line 无从生效")
        # 区间颠倒：直接指出而不是静默交换（LLM 传反了应反思修正）
        if end < start:
            return ToolResult(ok=False, error=f"end_line={end} 小于 start_line={start}")
        # 尾行越界钳到文件尾：宽容策略——LLM 常凭记忆估行号，硬拒反而打断工作流
        end = min(end, total)
        selected = lines[start - 1 : end]
        return ToolResult(
            ok=True,
            output=self._truncate("\n".join(selected)),
            meta={
                "path": self._rel(target),
                "total_lines": total,
                "start_line": start,
                "end_line": end,
            },
        )
