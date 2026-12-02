"""search_code 工具——正则/子串代码搜索（规格 §8.3，禁止 embedding）。

架构位置：本模块属于 tools/native/ 只读工具层，上游是 build_registry 装配
与 Guard（路径校验主防线，本层另有兜底），下游依赖 base_tool 的截断、
core/types 的 ToolResult。

依赖边界：允许依赖标准库（os / fnmatch / re）与 codefix.tools.base_tool /
codefix.core.types；禁止 import codefix.sandbox（纯读遍历在 Agent 进程内
完成）；禁止任何向量检索/embedding 依赖（规格 §1.3 非目标的红线）。

关键概念：
    - 「无 RAG 搜索」：只做行级子串/正则匹配——这是规格 §8.4「上下文获取
      靠 traceback + AST + 符号图、禁止向量检索」的工具层对应物。
    - 「结果预算」：max_results（默认 50、硬顶 500）控制收集规模——命中
      数达到上限即停止扫描，剩余匹配不再读，宁可提示「可能还有更多」。
    - 「大文件跳过」：超过 1MB 的文件不搜——搜索目标是源码文本而非数据
      文件，大文件几乎必是数据/日志/二进制，读了只会拖慢整树遍历。
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Any

from codefix.core.types import ToolResult
from codefix.tools.base_tool import BaseNativeTool

# 噪声目录集合：与 list_dir 同一策略（依赖缓存/构建产物无缺陷定位价值）
_NOISE_DIRS = frozenset(
    {".git", "__pycache__", ".venv", ".mypy_cache", ".pytest_cache", ".ruff_cache", "node_modules",
     "build", "dist", ".tox", ".eggs"}
)

# 命中收集硬顶：500 是防御 LLM 传入天文数字的护栏；正常搜索 50 条已足够
# 定位（超过就该换更精确的 pattern 或加 glob 过滤）
_MAX_RESULTS_CAP = 500

# 默认收集上限：50 条命中 ≈ 一次观察的信息上限（再多也被 max_output_chars 截掉）
_DEFAULT_MAX_RESULTS = 50

# 单文件大小上限（字节）：超过即跳过，理由见模块 docstring「大文件跳过」
_MAX_FILE_BYTES = 1_000_000


class SearchCodeTool(BaseNativeTool):
    """在全仓库按子串或正则搜索代码行。

    职责一句话：locator 角色的主力取证工具——从 traceback 里的函数名 /
    错误信息出发定位源码位置。
    关键属性：name='search_code'；requires_approval=False（纯只读）；参数
    pattern（必填）、glob（可选文件过滤）、regex（默认 False）、
    max_results（默认 50）。
    生命周期：build_registry 按任务仓库实例化，随 Run 存活，跨仓库不可复用。
    并发与可变状态：无内部状态；每次 run 独立全树扫描。
    """

    name = "search_code"
    description = "在全仓库按子串或正则搜索代码行，输出 path:行号: 行文本；可用 glob 过滤文件。"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "搜索模式：子串或正则（regex=true 时）"},
            "glob": {"type": "string", "description": "文件名/路径过滤，如 *.py；缺省搜全部文件"},
            "regex": {"type": "boolean", "description": "是否把 pattern 当正则（默认 false）"},
            "max_results": {"type": "integer", "description": "命中收集上限（默认 50，上限 500）"},
        },
        "required": ["pattern"],
    }
    requires_approval = False

    def run(self, **kwargs: Any) -> ToolResult:
        """扫描仓库并收集命中行。

        一段话总述：execute 节点经 ToolRegistry.execute 调入；正则预编译 →
        os.walk 全树（剔除噪声目录）→ 逐文件逐行匹配 → 收集至 max_results
        停。

        Args:
            pattern: 搜索模式；regex=True 时按正则（非法正则直接报错而非
                当子串——静默降级会让 Agent 误判搜索结果）。
            glob: 文件过滤模式；含 "/" 时按相对路径整体匹配（如 "src/*.py"），
                否则只按文件名匹配（如 "*.py"）。
            regex: 是否正则模式，默认 False（子串匹配更常见且零歧义）。
            max_results: 收集上限；缺省 50，钳到 [1, 500]。

        Returns:
            ok=True：output 为 "path:lineno: 行文本" 列表 + 末尾统计行
            （命中数、是否达上限、扫描文件数）；零命中也是成功（输出
            "未找到匹配"）。meta 含 matches / scanned / limit_reached。
            ok=False：pattern 缺失 / 正则非法 / 参数类型错误。

        Raises:
            无（一切可预期失败转 ok=False；意外异常由 registry.execute 兜底）。

        Side Effects:
            只读遍历仓库文件；无任何写操作。

        Example:
            >>> tool = SearchCodeTool(repo_root, sandbox, settings)  # doctest 不可运行
            >>> tool.run(pattern="def add", glob="*.py").ok
            True
        """
        pattern = kwargs.get("pattern")
        # pattern 必填校验：空模式匹配一切行，属于参数错误而非合法搜索
        if not isinstance(pattern, str) or not pattern:
            return ToolResult(ok=False, error="参数 pattern 缺失或为空")
        regex_flag = bool(kwargs.get("regex", False))
        glob_pat = kwargs.get("glob")
        # glob 只接受字符串：传其它类型属于参数错误，报错优于静默忽略
        if glob_pat is not None and not isinstance(glob_pat, str):
            return ToolResult(ok=False, error="参数 glob 必须是字符串（fnmatch 模式）")
        max_results = kwargs.get("max_results", _DEFAULT_MAX_RESULTS)
        # 上限钳制：非整数/越界报错；硬顶理由见 _MAX_RESULTS_CAP 注释
        if isinstance(max_results, bool) or not isinstance(max_results, int):
            return ToolResult(
                ok=False, error=f"参数 max_results 必须是整数（1..{_MAX_RESULTS_CAP}）"
            )
        if max_results < 1 or max_results > _MAX_RESULTS_CAP:
            return ToolResult(
                ok=False,
                error=f"参数 max_results={max_results} 超出范围 1..{_MAX_RESULTS_CAP}",
            )
        compiled: re.Pattern[str] | None = None
        # 正则模式预编译：非法模式立刻报错（见 Args 的不静默降级理由）
        if regex_flag:
            try:
                compiled = re.compile(pattern)
            except re.error as exc:
                return ToolResult(ok=False, error=f"正则模式非法: {exc}")
        matches: list[str] = []
        scanned = 0
        limit_reached = False
        # os.walk 全树：topdown=True 才能就地裁剪 dirnames 阻止噪声目录下钻
        for dirpath, dirnames, filenames in os.walk(self.repo_root):
            # 就地剔除噪声目录：os.walk 依据修改后的 dirnames 决定是否进入
            dirnames[:] = [d for d in dirnames if d not in _NOISE_DIRS]
            for filename in filenames:
                rel = (Path(dirpath) / filename).relative_to(self.repo_root).as_posix()
                # glob 过滤：含 / 匹配整个相对路径（目录限定），否则只匹配文件名
                if glob_pat is not None and not fnmatch.fnmatch(
                    rel if "/" in glob_pat else filename, glob_pat
                ):
                    continue
                try:
                    # 大文件跳过：见 _MAX_FILE_BYTES 注释
                    if os.path.getsize(os.path.join(dirpath, filename)) > _MAX_FILE_BYTES:
                        continue
                    content = Path(dirpath, filename).read_text(
                        encoding="utf-8", errors="replace"
                    )
                except OSError:
                    # 读不了的单个文件（权限/并发消失）：跳过继续，搜索不因
                    # 单点中断——这是「尽力取证」工具的合理取舍
                    continue
                scanned += 1
                # 命中判定：正则用 search（行内任意位置），子串用 in
                for lineno, line in enumerate(content.splitlines(), start=1):
                    hit = bool(compiled.search(line)) if compiled is not None else (pattern in line)
                    if hit:
                        matches.append(f"{rel}:{lineno}: {line.strip()}")
                        # 达到预算即停止收集：继续收集只会被截断丢弃
                        if len(matches) >= max_results:
                            limit_reached = True
                            break
                # 双层循环的内层 break 后需再退出 walk 外层（见下方统一判定）
                if limit_reached:
                    break
            if limit_reached:
                break
        # 零命中也是成功：让 Agent 看到明确的「没有」而不是一条错误
        if not matches:
            return ToolResult(
                ok=True,
                output=f"未找到匹配（pattern={pattern!r}，扫描 {scanned} 个文件）",
                meta={"matches": 0, "scanned": scanned, "limit_reached": False},
            )
        # 统计行放尾部：命中列表在前，符合头部优先的阅读习惯
        summary = f"共 {len(matches)} 处匹配，扫描 {scanned} 个文件"
        # 达上限时明示「可能还有更多」，防 Agent 把截断当全量
        if limit_reached:
            summary += f"（已达 max_results={max_results} 上限，可能还有更多匹配）"
        return ToolResult(
            ok=True,
            output=self._truncate("\n".join(matches) + f"\n{summary}"),
            meta={"matches": len(matches), "scanned": scanned, "limit_reached": limit_reached},
        )
