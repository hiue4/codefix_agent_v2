"""apply_patch 工具与自足 unified diff 应用器（规格 §8.3）。

架构位置：本模块属于 tools/native/ 写类工具层，上游是 build_registry 装配、
Guard（requires_approval=True → 人工审批）与测试文件保护（§8.8 第 3 条的
主防线在 Guard），下游依赖 base_tool 的路径兜底与截断、core/types 的
ToolResult。

依赖边界：允许依赖标准库（re / difflib / dataclasses）与
codefix.tools.base_tool / codefix.core.types；禁止 import codefix.sandbox
（补丁应用在 Agent 进程内直接完成——路径已 Guard + 工具层双重校验，且
docker 沙箱里未必装了 patch/git 命令，自足实现才是可移植的）；禁止依赖
store（diff 经 meta 交上游落库）。

关键概念：
    - 「自足 diff 应用器」：不依赖外部 patch / git apply 命令，解析与应用
      逻辑全部在本模块内完成——沙箱环境差异不影响可用性（规格明确要求）。
    - 「hunk 定位」：@@ 头的行号只是「声明」，先按声明行号精确匹配上下文；
      失败时在 ±20 行窗口内扫描——LLM 生成的 diff 行号经常漂移，但上下文
      内容本身几乎总是对的。窗口内必须「唯一匹配」才接受：宁可失败让
      Agent 重读文件重写 diff，也不盲改某个同名代码块。
    - 「原坐标应用」：多个 hunk 的行号都基于原始文件；实现上用「复制游标
      + 逐 hunk 发射」在原文件行列表上顺序应用，天然免疫前一个 hunk 改变
      行数导致的坐标漂移。
    - 「No newline at end of file 标记」：紧跟某 diff 行的反斜杠标记行，表示
      该行在对应文件版本中没有行尾换行；上下文行原样复制保留原换行状态、
      新增行按标记决定是否带换行——与 GNU patch 的语义对齐。
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any

from codefix.core.types import ToolResult
from codefix.tools.base_tool import BaseNativeTool, PathEscapeError

# hunk 头正则：POSIX unified diff 惯例——计数部分省略意为 1（如 @@ -3 +3 @@）；
# 头部之后 git 附加的「函数上下文」文本不参与解析，前缀匹配即止
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

# 紧凑 hunk 头：只有 @@ 没有行号（LLM 的常见输出风格，SWE-bench 式编辑块）。
# 行号缺失时定位退化为「全文唯一匹配」——上下文内容本身就是最好的坐标。
_COMPACT_HEADER_RE = re.compile(r"^@@\s*$")

# Codex 外壳元行：OpenAI 系模型常把补丁裹在 *** Begin Patch / *** End Patch
# 里，块前缀 *** Update File: <path>（实测样本 run-b149e483205a：模型连续
# 4 次发这种格式全部被拒——外壳之内其实已是本应用器支持的紧凑格式）。
_CODEX_SHELL_RE = re.compile(r"^\*\*\* (?:Begin Patch|End Patch|(?:Update|Add|Delete) File: .+)$")

# 模糊匹配窗口（行数）：规格 §8.3 指定 ±20；LLM 生成 diff 的行号漂移典型在
# 几行到十几行之间，20 行足以覆盖且小于绝大多数函数体——不会把搜索扩大到
# 相邻函数造成跨块误配
_FUZZY_WINDOW = 20

# unified diff 上下文行数：与 write_file 生成的 diff 对齐（规格 §8.3：上下文 3 行）
_DIFF_CONTEXT_LINES = 3


@dataclass
class _HunkLine:
    """hunk 正文中的单行及其新旧行归属。

    职责一句话：一行 diff 正文的最小载体，tag 区分它属于旧块还是新块。
    关键属性：tag 取值 ' '（上下文行）/ '-'（删除行）/ '+'（新增行）；
    text 为不含行尾换行的行内容；no_newline 标记该行在对应文件版本中
    无行尾换行（来自「No newline」标记行），默认 False。
    生命周期：由 _parse_diff 创建、被 _apply_hunks 消费，单次补丁内短命。
    并发与可变状态：no_newline 在解析阶段就地置位、应用阶段只读；无并发。
    """

    tag: str
    text: str = ""
    no_newline: bool = False


@dataclass
class _Hunk:
    """单个 hunk：@@ 头声明 + 正文行集合。

    职责一句话：一段改动的完整描述——头声明新旧区间，正文描述行级内容。
    关键属性：old_start/old_count 旧文件区间（1 基行号与行数，-0,0 表示
    新文件）；new_start/new_count 新文件区间；unknown_position 标记紧凑
    格式（@@ 无行号，定位靠全文唯一匹配）；lines 为 _HunkLine 列表。
    生命周期：_parse_diff 产出 → 行数校验 → _apply_hunks 消费，短命。
    并发与可变状态：解析期追加 lines，应用期只读；无并发。
    """

    old_start: int = 0
    old_count: int = 0
    new_start: int = 0
    new_count: int = 0
    unknown_position: bool = False
    lines: list[_HunkLine] = field(default_factory=list)

    @property
    def old_texts(self) -> list[str]:
        """按序取出 hunk 在旧文件中的行内容（上下文 + 删除行）。

        一段话总述：hunk 定位匹配的「期望文本」——_apply_hunks 拿它逐行
        对比原文件，精确或模糊命中都基于这份序列。

        Args:
            无（纯读实例字段）。

        Returns:
            旧块行内容列表（不含行尾换行）；纯新增 hunk（无上下文与删除行）
            返回空列表。

        Raises:
            无。

        Side Effects:
            无。

        Example:
            无（见 _match_at 的调用处）。
        """
        return [hl.text for hl in self.lines if hl.tag in (" ", "-")]

    @property
    def is_pure_addition(self) -> bool:
        """是否纯新增 hunk（无上下文行也无删除行）。

        Args:
            无（纯读 lines）。

        Returns:
            True 时该 hunk 在旧文件中没有锚点，紧凑格式下无法定位。
        """
        return not any(hl.tag in (" ", "-") for hl in self.lines)


def _parse_hunk_header(raw: str) -> _Hunk:
    """解析 @@ 头行为 _Hunk 骨架（正文行为空）。

    一段话总述：_parse_diff 遇到每条 @@ 行时的构造入口；只解析四个数字，
    不信任头部里的文件路径（路径由工具参数 path 提供）。兼容两种风格：
    标准 POSIX 头（@@ -3,2 +3,2 @@）与紧凑头（@@ 无行号——LLM 的
    SWE-bench 式编辑块，实测 DeepSeek 即输出此风格）。

    Args:
        raw: @@ 头行原文（可能带 git 附加的函数上下文尾巴）。

    Returns:
        行数声明齐全、正文为空的 _Hunk；紧凑头标记 unknown_position=True
        （行号视为未知，由应用阶段全文唯一匹配定位）。

    Raises:
        ValueError: 头格式既非标准也非紧凑（无法理解的一律显式报错）。

    Side Effects:
        无。

    Example:
        >>> _parse_hunk_header("@@ -3,2 +3,2 @@").old_start
        3
        >>> _parse_hunk_header("@@").unknown_position
        True
    """
    matched = _HUNK_HEADER_RE.match(raw)
    if matched is not None:
        # 计数省略意为 1（POSIX 惯例：@@ -3 +3 @@ 即各 1 行）
        old_start = int(matched.group(1))
        old_count = int(matched.group(2)) if matched.group(2) is not None else 1
        new_start = int(matched.group(3))
        new_count = int(matched.group(4)) if matched.group(4) is not None else 1
        return _Hunk(
            old_start=old_start, old_count=old_count,
            new_start=new_start, new_count=new_count,
        )
    # 紧凑头（@@ 无行号）：LLM 常见输出，行号未知 → 全文唯一匹配定位
    if _COMPACT_HEADER_RE.match(raw):
        return _Hunk(unknown_position=True)
    # 两种风格都不符才报错：头部是 diff 的骨架，无法理解的一律显式拒绝
    raise ValueError(f"hunk 头格式非法: {raw[:60]!r}")


def _validate_counts(hunk: _Hunk) -> None:
    """校验 hunk 正文行数与 @@ 头声明一致。

    一段话总述：每个 hunk 收尾时的一致性闸门——行数对不上的 diff 是残缺品
    （LLM 常见失误），继续应用只会产生错位文件。紧凑头（无行号声明）跳过
    数值校验并把实际行数回填进 hunk（供错误消息与报告引用）。

    Args:
        hunk: 已收集完全部正文的 hunk。

    Returns:
        无（校验通过即静默返回）。

    Raises:
        ValueError: 标准头的正文行数与声明不符（紧凑头不适用数值校验）。

    Side Effects:
        紧凑头时就地回填 old_count/new_count。

    Example:
        无（内部闸门）。
    """
    old = sum(1 for hl in hunk.lines if hl.tag in (" ", "-"))
    new = sum(1 for hl in hunk.lines if hl.tag in (" ", "+"))
    if hunk.unknown_position:
        # 紧凑头没有可校验的声明：回填实际值即可
        hunk.old_count, hunk.new_count = old, new
        return
    # 双向校验：多行少行都拒（残缺 diff 不可信）
    if old != hunk.old_count or new != hunk.new_count:
        raise ValueError(
            f"hunk(@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count} @@) "
            f"正文行数与头声明不符（实际 {old} 旧行 / {new} 新行）"
        )


def _parse_diff(diff_text: str) -> list[_Hunk]:
    r"""解析 unified diff 文本为 hunk 列表（自足应用器的第一段）。

    一段话总述：ApplyPatchTool.run 调入；把自由格式 diff 文本规整成结构化
    hunk 序列，所有「无法理解」的输入在这里以 ValueError 终止。

    Args:
        diff_text: unified diff 原文；---/+++/diff --git/index 等头部行忽略
            （单文件工具的路径以参数为准，头部路径不可信）；@@ 头之前的
            一切非头行同样忽略（正文从第一个 @@ 开始）。

    Returns:
        按出现顺序排列的 hunk 列表，每个 hunk 行数已校验一致。

    Raises:
        ValueError: 文本中没有任何 @@ hunk 头；hunk 头格式非法；正文行数与
            头声明不符；出现无法归类的行（既非 +/-/空格开头也非标记行）。

    Side Effects:
        无（纯解析）。

    Example:
        >>> [h.old_start for h in _parse_diff("@@ -1,1 +1,1 @@\n-a\n+x")]
        [1]
    """
    hunks: list[_Hunk] = []
    current: _Hunk | None = None
    # 逐行状态机：current 是否为 None 区分「头部区」与「正文区」两种状态
    for raw in diff_text.splitlines():
        # Codex 外壳元行（*** Begin/End Patch、*** Update/Add/Delete File）：
        # 剥壳取核——外壳之内通常已是本应用器支持的 @@ 紧凑格式（实测
        # 样本即如此）。正文区内遇到 Update File（多文件补丁）则收尾当前
        # hunk 继续解析；单文件工具以参数 path 为准，多文件场景罕见不深究。
        if _CODEX_SHELL_RE.match(raw):
            if current is not None:
                _validate_counts(current)
                hunks.append(current)
                current = None
            continue
        if raw.startswith("@@"):
            # 新 hunk 开始：上一个 hunk 先收尾校验（行数闸门见 _validate_counts）
            if current is not None:
                _validate_counts(current)
                hunks.append(current)
            current = _parse_hunk_header(raw)
            continue
        if current is None:
            # 尚未进入任何 hunk：---/+++/diff --git/index 等头部或垃圾行，
            # 一律跳过（路径信任策略见 Args 说明）
            continue
        if raw.startswith("\\"):
            # 「No newline at end of file」标记：作用于紧邻的上一行（不能
            # 凭空出现，否则是行序错乱的残缺 diff）
            if not current.lines:
                raise ValueError("diff 行序错误：No-newline 标记出现在 hunk 首行之前")
            current.lines[-1].no_newline = True
            continue
        if raw == "":
            # 空行：某些工具会剥掉上下文行的前导空格，按空上下文行容错
            current.lines.append(_HunkLine(tag=" ", text="", no_newline=False))
            continue
        tag, text = raw[0], raw[1:]
        # 正文行 tag 只允许三种：上下文/删除/新增；其它即无法理解
        if tag not in (" ", "+", "-"):
            raise ValueError(f"无法解析的 diff 行: {raw[:60]!r}")
        current.lines.append(_HunkLine(tag=tag, text=text, no_newline=False))
    # 收尾：最后一个 hunk 别漏掉（循环里只有见到下一个 @@ 才收尾上一个）
    if current is not None:
        _validate_counts(current)
        hunks.append(current)
    # 一个 hunk 都没有：说明输入根本不是 diff，明确报错
    if not hunks:
        raise ValueError("diff 中未找到任何 @@ hunk 头")
    return hunks


def _match_at(lines: list[str], pos: int, old_texts: list[str]) -> bool:
    """判断原文件从第 pos 行起是否与 hunk 旧块逐行一致。

    一段话总述：hunk 定位的原子操作——精确匹配与 ±20 行模糊窗口扫描都用它。

    Args:
        lines: 原文件行（splitlines(keepends=True)，保留行尾换行）。
        pos: 候选起点（0 基）。
        old_texts: hunk 旧块行内容（不含行尾换行）。

    Returns:
        全部行内容一致返回 True；越界或任一行不一致返回 False。比较时剥掉
        行尾 \r/\n：换行语义由发射端处理，匹配只看内容本身（Windows CRLF
        文件与 LF diff 也能对上）。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        >>> _match_at(["x\n"], 0, ["x"])
        True
    """
    # 越界（含负起点）直接失败：调用方会转入模糊窗口继续找
    if pos < 0 or pos + len(old_texts) > len(lines):
        return False
    for i, expected in enumerate(old_texts):
        # 逐行比较（剥行尾换行的理由见 Returns）
        if lines[pos + i].rstrip("\r\n") != expected.rstrip("\r\n"):
            return False
    return True


def _apply_hunks(lines: list[str], hunks: list[_Hunk]) -> list[str]:
    """把全部 hunk 按声明顺序应用到原文件行列表，返回新行列表。

    一段话总述：自足应用器的第二段（第一段是 _parse_diff）；「复制游标」从
    原文件顺序搬运未改动行，hunk 命中处发射新块——所有 hunk 的行号都基于
    原文件坐标，该结构天然免疫「前一个 hunk 改变行数」的坐标漂移问题。

    Args:
        lines: 原文件行（keepends=True，保留行尾换行）。
        hunks: 已解析且行数校验通过的 hunk 列表（按 diff 出现顺序）。

    Returns:
        应用后的新行列表（同样保留行尾换行）；纯内存结果，写盘由调用方在
        成功后完成——失败时磁盘保持旧状态（原子性）。

    Raises:
        ValueError: 某 hunk 定位失败（无匹配 / 窗口内匹配不唯一），消息带
        hunk 序号供 Agent 理解该重读文件重写 diff。

    Side Effects:
        无（见 Args 的原子性说明）。

    Example:
        >>> _apply_hunks(["a\n", "b\n"], _parse_diff("@@ -1,1 +1,1 @@\\n-a\\n+x"))
        ['x\n', 'b\n']
    """
    result: list[str] = []
    # 复制游标：lines[cursor:] 是尚未搬进 result 的原始行，hunk 之间靠它衔接
    cursor = 0
    for idx, hunk in enumerate(hunks, start=1):
        old_texts = hunk.old_texts
        # 紧凑头（无行号声明）：全文唯一匹配定位。纯新增（无上下文）没有
        # 锚点，明确报错让 Agent 补上下文而不是盲猜位置。
        if hunk.unknown_position:
            if not old_texts:
                raise ValueError(
                    f"第 {idx} 个 hunk 是紧凑格式且无上下文/删除行，无法定位；"
                    "请提供至少一行上下文（旧文件中真实存在的行）"
                )
            candidates = [
                p for p in range(cursor, len(lines) - len(old_texts) + 1)
                if _match_at(lines, p, old_texts)
            ]
            # 零匹配：上下文与文件内容对不上（hunk 世界线不符）
            if not candidates:
                raise ValueError(
                    f"第 {idx} 个 hunk（紧凑格式）在全文件中未找到匹配的上下文"
                )
            # 多处匹配：拒绝盲改（宁可失败也不改错同名代码块）
            if len(candidates) > 1:
                raise ValueError(
                    f"第 {idx} 个 hunk（紧凑格式）在全文件中有 {len(candidates)} 处匹配，"
                    "拒绝盲改（请补足上下行使匹配唯一）"
                )
            pos = candidates[0]
        else:
            # 声明起点（0 基）：@@ -N 的 N 是 1 基行号；-0 表示新文件 → 映射到 0
            declared = max(hunk.old_start - 1, 0)
            pos_n: int | None = None
            # 先试精确：声明行号处直接匹配（绝大多数规范 diff 一步命中）
            if declared >= cursor and _match_at(lines, declared, old_texts):
                pos_n = declared
            else:
                # 精确失败 → ±20 行窗口内找「唯一」匹配（窗口取值理由见 _FUZZY_WINDOW）
                lo = max(cursor, declared - _FUZZY_WINDOW)
                hi = min(len(lines) - len(old_texts), declared + _FUZZY_WINDOW)
                candidates = [p for p in range(lo, hi + 1) if _match_at(lines, p, old_texts)]
                # 零匹配：上下文都对不上，文件内容与 diff 的世界线不符
                if not candidates:
                    raise ValueError(
                        f"第 {idx} 个 hunk 未找到匹配（含 ±{_FUZZY_WINDOW} 行模糊窗口）"
                    )
                # 多处匹配：拒绝盲改（宁可失败也不改错同名代码块，见模块 docstring）
                if len(candidates) > 1:
                    raise ValueError(
                        f"第 {idx} 个 hunk 在 ±{_FUZZY_WINDOW} 行窗口内"
                        f"有 {len(candidates)} 处匹配，拒绝盲改（请补足上下文行使匹配唯一）"
                    )
                pos_n = candidates[0]
            pos = pos_n
        # 搬运 hunk 之前的未改动行
        result.extend(lines[cursor:pos])
        # 发射 hunk 正文；j 是原文件同步游标（上下文行从原文件原样复制）
        j = pos
        for hl in hunk.lines:
            if hl.tag == "-":
                # 删除行：只前进原文件游标，不输出
                j += 1
            elif hl.tag == "+":
                # 新增行：行尾换行与否由 No-newline 标记决定
                result.append(hl.text + ("" if hl.no_newline else "\n"))
            else:
                # 上下文行原样复制：保留原文件行尾（含末行无换行的情形）
                result.append(lines[j])
                j += 1
        cursor = j
    # 搬运最后一个 hunk 之后的全部剩余行
    result.extend(lines[cursor:])
    return result


class ApplyPatchTool(BaseNativeTool):
    """应用 unified diff 到单个文件（危险写操作，需人工审批）。

    职责一句话：Agent 修代码的首选手段（规格 §10.2 行为准则 1「优先
    apply_patch 做最小修改」），自带定位容错与原子性保证。
    关键属性：name='apply_patch'；requires_approval=True（Guard 第 4 级判
    NEED_APPROVAL）；参数 path 与 diff（均必填字符串）。
    生命周期：build_registry 按任务仓库实例化，随 Run 存活，跨仓库不可复用。
    并发与可变状态：无内部状态；每次 run 独立读改写。
    """

    name = "apply_patch"
    description = (
        "应用 unified diff 补丁到指定文件（自足应用器：按上下文行定位，"
        "行号漂移时在 ±20 行窗口内找唯一匹配）；任一 hunk 失败则整体不写。"
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对仓库根的目标文件路径"},
            "diff": {"type": "string", "description": "unified diff 文本（含 @@ hunk 头）"},
        },
        "required": ["path", "diff"],
    }
    requires_approval = True

    def run(self, **kwargs: Any) -> ToolResult:
        """应用补丁：解析 → 定位 → 试算 → 写回（原子）。

        一段话总述：execute 节点（Guard ALLOW + 审批通过后）调入；四步串行，
        任何一步失败都在写盘之前返回——磁盘永远保持旧状态或全新状态。

        Args:
            path: 目标文件（相对仓库根）。文件不存在时 diff 必须是新建文件
                补丁（@@ -0,0 +1,N @@），否则报错。
            diff: unified diff 文本。声明新建文件（-0,0）而目标已有非空内容
                时拒绝——防静默覆盖。

        Returns:
            ok=True：output 为应用摘要；meta 含 diff（写前生成的改动后整体
            diff，patches 表与 critic 消费）、path、hunks（hunk 数）。
            ok=False：路径越界 / diff 解析失败 / hunk 定位失败（error 指明
            第几个 hunk 与原因）/ 新旧文件状态不符。

        Raises:
            无（可预期失败转 ok=False；意外 IO 异常由 registry.execute 兜底）。

        Side Effects:
            成功时写回目标文件（可能创建父目录）；失败时不写（原子性）。

        Example:
            >>> tool = ApplyPatchTool(repo_root, sandbox, settings)  # doctest 不可运行
            >>> tool.run(path="calc.py", diff="@@ -1,2 +1,2 @@\\n def f():\\n-a\\n+b").ok
            True
        """
        path = kwargs.get("path")
        diff_text = kwargs.get("diff")
        # 参数前置校验：可读错误优于 TypeError 堆栈
        if not isinstance(path, str) or not path:
            return ToolResult(ok=False, error="参数 path 缺失或不是字符串")
        if not isinstance(diff_text, str) or not diff_text.strip():
            return ToolResult(ok=False, error="参数 diff 缺失或为空")
        # 路径兜底：越界（../ 穿越、仓库外绝对路径）在这里被拦下
        try:
            target = self._resolve(path)
        except PathEscapeError as exc:
            return self._escape_result(exc)
        rel = self._rel(target)
        # 读旧内容：errors=replace 与 read_file 同策略（见其模块 docstring）
        if target.exists():
            try:
                old_lines = target.read_text(encoding="utf-8", errors="replace").splitlines(
                    keepends=True
                )
            except OSError as exc:
                # 目标是目录/权限问题：此时不该有任何写入发生
                return ToolResult(ok=False, error=f"读取目标失败: {exc}")
        else:
            # None 哨兵：区分「文件不存在」与「存在但为空」两种后续分支
            old_lines = None
        # 解析 diff：结构化失败在这里暴露（无 hunk / 行数不符 / 乱行）
        try:
            hunks = _parse_diff(diff_text)
        except ValueError as exc:
            return ToolResult(ok=False, error=f"diff 解析失败: {exc}")
        # 文件不存在：只有「新建文件补丁」（标准头 -0,0 或紧凑头纯新增）合法
        if old_lines is None:
            if any(h.old_start != 0 for h in hunks):
                return ToolResult(
                    ok=False,
                    error=f"文件不存在: {path}，且 diff 不是新建文件补丁（@@ 头应形如 -0,0 +1,N）",
                )
            old_lines = []
        # 反向防护：diff 声明新建而目标已有非空内容 → 拒绝（见 Args 的覆盖防护）。
        # 紧凑头（unknown_position）的 old_start 默认值无声明语义，不参与此判定。
        elif old_lines and any(
            h.old_start == 0 and not h.unknown_position for h in hunks
        ):
            return ToolResult(
                ok=False,
                error=f"diff 声明新建文件（-0,0），但 {path} 已存在非空内容；请改用常规 hunk",
            )
        # 试算：定位与应用全部在内存完成，失败时磁盘未被触碰
        try:
            new_lines = _apply_hunks(old_lines, hunks)
        except ValueError as exc:
            # 原子语义：hunk 定位失败时文件尚未写入，直接返回失败即可
            return ToolResult(ok=False, error=f"补丁应用失败: {exc}")
        new_text = "".join(new_lines)
        # 写前生成改动后的整体 diff（与 write_file 同格式）：patches 表、
        # critic 审查与 Dashboard Diff 页都消费 meta["diff"]
        full_diff = "".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=_DIFF_CONTEXT_LINES,
            )
        )
        # 新建文件补丁可能带出新目录：连目录一起创建（已存在时 no-op）
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new_text, encoding="utf-8")
        return ToolResult(
            ok=True,
            output=f"已应用 {len(hunks)} 个 hunk 到 {rel}",
            meta={"diff": full_diff, "path": rel, "hunks": len(hunks)},
        )
