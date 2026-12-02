"""list_dir 工具——列目录树（规格 §8.3）。

架构位置：本模块属于 tools/native/ 只读工具层，上游是 build_registry 装配
与 Guard（路径校验主防线，本层另有兜底），下游依赖 base_tool 的路径兜底与
截断、core/types 的 ToolResult。

依赖边界：允许依赖标准库（pathlib）与 codefix.tools.base_tool /
codefix.core.types；禁止 import codefix.sandbox（目录遍历在 Agent 进程内
直接完成，只读无副作用）与 store / context 等业务模块。

关键概念：
    - 「噪声目录」：.git / __pycache__ / .venv / node_modules 等依赖缓存与
      构建产物目录——列出来对定位缺陷毫无信息量，只会烧 token，统一跳过。
    - 「深度预算」：depth 参数限制下钻层数（默认 2、硬顶 8）——巨型仓库
      全树遍历的输出会瞬间击穿 max_output_chars，截断后反而更难读。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from codefix.core.types import ToolResult
from codefix.tools.base_tool import BaseNativeTool, PathEscapeError

# 噪声目录集合（见模块 docstring）：目录名精确匹配才跳过，不做子串误伤
_NOISE_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "build",
        "dist",
    }
)

# depth 缺省值：两层足以看清「顶层文件 + 包目录 + 包内文件」的结构，
# 再深就该用 search_code 定点查而不是整树盲扫
_DEFAULT_DEPTH = 2

# depth 硬顶：8 层覆盖最深的多级包嵌套；超过它几乎必然是想全树扫描，
# 截断会毁掉输出的可用性，不如直接拒绝让 Agent 改用 search_code
_MAX_DEPTH = 8


class ListDirTool(BaseNativeTool):
    """列出目录树（目录名带 / 后缀，深度受限）。

    职责一句话：Agent 初诊阶段建立仓库结构认知的入口工具（locator 角色
    工具矩阵成员）。
    关键属性：name='list_dir'；requires_approval=False（纯只读）；参数
    path（缺省 "." 即仓库根）与 depth（缺省 2、1..8）。
    生命周期：build_registry 按任务仓库实例化，随 Run 存活，跨仓库不可复用。
    并发与可变状态：无内部状态；每次 run 独立遍历。
    """

    name = "list_dir"
    description = "列出目录树（目录名带 / 后缀；自动跳过 .git/__pycache__ 等噪声目录）。"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对仓库根的目录路径；缺省为仓库根"},
            "depth": {"type": "integer", "description": "下钻层数（缺省 2，上限 8）"},
        },
        "required": [],
    }
    requires_approval = False

    def run(self, **kwargs: Any) -> ToolResult:
        """解析参数并渲染目录树文本。

        一段话总述：execute 节点经 ToolRegistry.execute 调入；路径兜底 +
        深度钳制后交给 _walk_dir 递归收集，最后统一截断。

        Args:
            path: 目标目录（相对仓库根，缺省 "."）；resolve 后必须在仓库内。
            depth: 下钻层数；1 表示只列直接子项；缺省 2（见 _DEFAULT_DEPTH
                的取值理由），非整数或超出 [1, 8] 报错。

        Returns:
            ok=True：output 为树形文本（每行一个条目，目录以 / 结尾，子层
            以两个空格缩进）；meta 含 path 与 entries（条目数）。
            ok=False：路径越界 / 目标不是目录 / depth 非法。

        Raises:
            无（一切可预期失败转 ok=False；意外异常由 registry.execute 兜底）。

        Side Effects:
            只读目录结构；无任何写操作。

        Example:
            >>> tool = ListDirTool(repo_root, sandbox, settings)  # doctest 不可运行
            >>> tool.run(path="src").ok
            True
        """
        path = kwargs.get("path")
        depth = kwargs.get("depth", _DEFAULT_DEPTH)
        # depth 类型校验：bool 排除 + 整数范围钳制（理由见 _MAX_DEPTH 注释）
        if isinstance(depth, bool) or not isinstance(depth, int):
            return ToolResult(ok=False, error=f"参数 depth 必须是整数（1..{_MAX_DEPTH}）")
        if depth < 1 or depth > _MAX_DEPTH:
            return ToolResult(
                ok=False,
                error=f"参数 depth={depth} 超出允许范围 1..{_MAX_DEPTH}（深挖请改用 search_code）",
            )
        # path 缺省仓库根；显式传入时同样要做越界兜底
        try:
            root = self._resolve(path) if isinstance(path, str) and path else self.repo_root
        except PathEscapeError as exc:
            return self._escape_result(exc)
        # 目标必须是已存在的目录：列文件会误导 Agent 的后续路径决策
        if not root.is_dir():
            return ToolResult(ok=False, error=f"不是目录或不存在: {self._rel(root)}")
        out_lines: list[str] = []
        # remaining = depth-1：depth=1 只列直接子项（见 _walk_dir 语义）
        entries = self._walk_dir(root, "", depth - 1, out_lines)
        return ToolResult(
            ok=True,
            output=self._truncate("\n".join(out_lines)),
            meta={"path": self._rel(root), "entries": entries},
        )

    def _walk_dir(self, current: Path, prefix: str, remaining: int, out: list[str]) -> int:
        """递归收集目录树文本行，返回本层收集的条目数（含子层）。

        一段话总述：run 的递归实现；用「输出列表 + 前缀字符串」代替真树
        结构——Agent 消费的只是文本，中间结构纯属浪费。

        Args:
            current: 当前遍历的目录（已在仓库内，由 _resolve 保证）。
            prefix: 当前层的缩进前缀（每层两个空格）。
            remaining: 剩余可下钻层数；0 表示本层是最后一层、只列不下钻。
            out: 输出行收集列表（调用方传入，本方法只追加）。

        Returns:
            本层及以下收集到的条目总数（目录与文件都计 1）。

        Raises:
            无（目录读失败降级为标注行，见 except 分支）。

        Side Effects:
            向 out 追加行；读目标目录（只读）。

        Example:
            无（见 run 的调用处）。
        """
        try:
            # 排序键：(是否文件, 名字小写)——目录在前、文件在后，同类按名排序，
            # 保证同一仓库两次遍历输出一致（可复现性）
            entries = sorted(current.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except OSError:
            # 无权限/目录消失：降级为一行标注而不是中断整棵树的遍历
            out.append(f"{prefix}[无法读取]")
            return 0
        count = 0
        for entry in entries:
            # 噪声目录跳过：见 _NOISE_DIRS 的理由（信息量/成本比太低）
            if entry.is_dir() and entry.name in _NOISE_DIRS:
                continue
            if entry.is_dir():
                # 目录行以 / 结尾：让 Agent 一眼区分目录与文件
                out.append(f"{prefix}{entry.name}/")
                count += 1
                # remaining>0 才继续下钻：深度预算见 run 的 depth 语义
                if remaining > 0:
                    count += self._walk_dir(entry, prefix + "  ", remaining - 1, out)
            else:
                out.append(f"{prefix}{entry.name}")
                count += 1
        return count
