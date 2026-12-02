"""从失败测试输出解析失败栈帧——无 RAG 上下文的第一优先信号（规格 §8.4 第 1 条）。

架构位置：本模块属于 context/ 上下文构建层。上游是 context/manager.py 的
ContextManager.build_context（diagnose 节点间接调用）；下游不依赖任何其它项目
模块，是本包最底层的纯函数集合。

依赖边界：仅依赖标准库（dataclasses / re）；禁止依赖 store/（架构红线，
规格 §16.3）；禁止任何 embedding / 向量 / 语义检索（规格 §1.3 无 RAG 红线）。

关键概念：
    - 「失败现场」：一次失败测试的完整 stdout/stderr 合并文本。pytest 与原生
      Python traceback 的帧行格式不同（『File "path", line N, in func』vs
      『path.py:N: in func』），test_runner 返回哪一种取决于命令与配置，
      因此两种格式都必须认。
    - 「解析不抛错」：测试输出千奇百怪（超时被杀、插件横幅、编码损坏），本
      模块把『解析不出』当作合法结果（targets 为空列表），让调用方按
      『空 targets → repo_map 补足』路线降级，绝不因输出畸形而中断 Run。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# 原生 Python traceback 帧行：『  File "a.py", line 2, in buggy_div』。
# 用 search 不锚定行首：原生帧行通常带缩进；捕获组 = 路径 / 行号 / 函数名。
_FRAME_NATIVE_RE = re.compile(r'File "([^"]+)", line (\d+)(?:, in (\S+))?')

# pytest 风格帧行：『a.py:2: in buggy_div』（路径打头、行号居中）。
# 行首要求非空白：帧行不缩进，而被展示的源码正文行缩进——以此区分「帧」与
# 「源码正文」（源码正文行里出现 xx.py:数字 也不该算帧）。
_FRAME_PYTEST_RE = re.compile(r"^(\S.*?\.py):(\d+): in (\S+)\s*$")

# pytest 定位尾行：『a.py:2: ZeroDivisionError』（无 in func，但指明出错文件）。
_FRAME_LOCATION_RE = re.compile(r"^(\S.*?\.py):(\d+):\s*\S.*$")

# pytest 错误详情行：『E   assert -1 == 2』 / 『E   ZeroDivisionError: ...』。
# 收集全部、取最后一条：pytest 把最接近根因的 E 行放在异常块末尾。
_ERROR_LINE_RE = re.compile(r"^E\s+(.+?)\s*$")

# 原生 traceback 的异常尾行：『ZeroDivisionError: division by zero』。
# 只认整行都像『异常类名(: 说明)』的行，避免把普通文本误判为异常。
_NATIVE_EXC_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Interrupt)(?::\s.*)?$"
)


@dataclass
class TracebackInfo:
    """一次失败测试输出的结构化解析结果。

    关键属性（单位与默认值）：
        targets: 去重后的失败文件路径列表，按帧在输出中出现的顺序排列；
            分隔符统一为 "/"，默认空列表。路径可能是相对 pytest rootdir 的
            相对路径，也可能是绝对路径——归一化到仓库相对路径由
            ContextManager._to_repo_rel 负责。
        error_line: 最后一行异常/断言文本（如 "ZeroDivisionError: division
            by zero"）；找不到时为空串（默认值），不抛错。
        raw_frames: 归一化帧行文本列表（"path:line[: in func]" 形态，含重复
            帧），供 notes 渲染与调试比对，默认空列表。

    生命周期：parse_traceback 每次调用新建一个实例；纯数据对象，构造后即弃。

    并发与可变状态：字段为普通 list/str（可变），但按约定构造后不再修改；
    多线程只读安全。跨线程传递时建议调用方视其为只读快照。
    """

    targets: list[str] = field(default_factory=list)
    error_line: str = ""
    raw_frames: list[str] = field(default_factory=list)


def _normalize_frame_path(path: str) -> str:
    """把栈帧路径归一化成统一比较形态（正斜杠、无 ./ 前缀）。

    parse_traceback 收集的路径要与 repo_map / symbol_graph 的键互相比较，
    三处必须用同一形态：正斜杠分隔、无 "./" 前缀的相对样式路径。

    Args:
        path: 栈帧里的原始路径文本，可能是 Windows 反斜杠、带 "./" 前缀、
            或绝对路径（绝对性保留，交给上层归一化到仓库根）。

    Returns:
        归一化后的路径字符串；不做存在性检查（解析层不碰文件系统）。

    Raises:
        无。纯字符串操作。

    Side Effects:
        无（纯函数）。

    Example:
        >>> _normalize_frame_path(".\\a.py")
        'a.py'
    """
    # 统一分隔符：Windows 反斜杠与 POSIX 正斜杠在后续所有模块中按 "/" 处理
    norm = path.replace("\\", "/").strip()
    # 去掉 "./" 前缀：pytest 相对输出常带它，去掉才能与仓库相对路径键一致
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _add_frame(
    path: str,
    lineno: str,
    func: str,
    seen: set[str],
    targets: list[str],
    raw_frames: list[str],
) -> None:
    """把一帧登记进 targets 与 raw_frames（去重、保序、剔除伪路径）。

    parse_traceback 的三种帧正则命中后都经本函数落账，统一去重与归一规则，
    避免三处重复写同一套逻辑。

    Args:
        path: 帧指向的文件路径原文（未归一化）。
        lineno: 帧行号（正则捕获的字符串，保持文本形态即可满足渲染需求）。
        func: 帧所在函数名；pytest 定位尾行没有函数名时传空串。
        seen: 已登记过的路径集合（调用方持有，用于 O(1) 去重判断）。
        targets: 输出目标列表（调用方持有，本函数就地 append）。
        raw_frames: 帧行文本列表（调用方持有，本函数就地 append，不去重）。

    Returns:
        无（结果写入 targets / raw_frames 两个就地参数）。

    Raises:
        无。

    Side Effects:
        就地修改 seen / targets / raw_frames。

    Example:
        >>> seen, targets, frames = set(), [], []
        >>> _add_frame("a.py", "2", "f", seen, targets, frames)
        >>> targets
        ['a.py']
    """
    norm = _normalize_frame_path(path)
    # 伪路径帧（"<string>"、"<frozen importlib._bootstrap_external>" 等）不是
    # 磁盘文件，进了 targets 只会污染后续的文件读取，直接剔除
    if norm.startswith("<") and norm.endswith(">"):
        return
    # raw_frames 无条件收集（允许重复）：完整帧序列是「谁调用谁」的线索
    raw_frames.append(f"{norm}:{lineno}" + (f": in {func}" if func else ""))
    # targets 去重保序：同一文件多帧只记一次，首次出现位置代表调用深度
    if norm not in seen:
        seen.add(norm)
        targets.append(norm)


def parse_traceback(output: str) -> TracebackInfo:
    """从失败测试输出文本解析失败栈帧与异常行（pytest 与原生双格式）。

    本函数是「初诊拿失败现场」链路的第一站：test_runner 跑完失败测试后，
    ContextManager.build_context 用它把原始输出变成结构化 targets，供后续
    符号图扩展与文件内容收集使用。

    Args:
        output: 测试命令的完整 stdout/stderr 合并文本。支持三种形态混排：
            pytest 风格（『___ test_x ___』段落 + 『a.py:2: in f』帧行 +
            『E   AssertionError』详情行）、原生 Python traceback
            （『File "a.py", line 2, in f』帧行 + 异常尾行）、以及完全
            解析不出的乱文本（返回空 targets）。

    Returns:
        TracebackInfo：targets 为去重后按出现顺序的文件路径（分隔符统一
        "/"）；error_line 为最后一行异常/断言文本（pytest 的 E 行优先，其次
        原生异常尾行；都找不到时为空串）；raw_frames 为归一化帧行列表。
        **解析不出任何帧时不抛错**——targets 为空是合法结果，调用方按
        「空 targets → repo_map 补足」路线降级。

    Raises:
        无。任何畸形输入都当作「解析不出」处理。

    Side Effects:
        无（纯函数，不碰文件系统、不保留任何跨调用状态）。

    Example:
        >>> info = parse_traceback('a.py:2: in buggy_div\\nE   ZeroDivisionError: x / 0')
        >>> info.targets
        ['a.py']
        >>> info.error_line
        'ZeroDivisionError: x / 0'
    """
    targets: list[str] = []
    seen: set[str] = set()
    raw_frames: list[str] = []
    # E 行收集全部、取最后一条：pytest 的根因详情在异常块末尾
    e_lines: list[str] = []
    # 原生异常尾行只记最后一条：原生 traceback 的最后一行才是异常本体
    native_exc = ""

    # 逐行扫描：帧行按出现顺序收集（顺序就是「谁调用谁」的线索）；行数与
    # 测试输出同量级（几十到几百行），无需流式处理
    for raw in output.splitlines():
        # 帧行无缩进语义参与匹配（原生帧带缩进、pytest 帧不带），先统一剥掉
        line = raw.strip()
        # 空行快速跳过：省掉对最常见噪声行跑五个正则
        if not line:
            continue
        native = _FRAME_NATIVE_RE.search(line)
        if native:
            # 原生帧行命中：group(3) 可能缺（『File "x", line 1』无 in 段）
            _add_frame(
                native.group(1), native.group(2), native.group(3) or "",
                seen, targets, raw_frames,
            )
            continue
        pytest_frame = _FRAME_PYTEST_RE.match(line)
        if pytest_frame:
            # pytest 帧行命中（含函数名形态）
            _add_frame(
                pytest_frame.group(1), pytest_frame.group(2), pytest_frame.group(3),
                seen, targets, raw_frames,
            )
            continue
        location = _FRAME_LOCATION_RE.match(line)
        if location:
            # pytest 定位尾行命中（无函数名，但仍指向出错文件）
            _add_frame(location.group(1), location.group(2), "", seen, targets, raw_frames)
            continue
        error_match = _ERROR_LINE_RE.match(line)
        if error_match:
            # pytest E 详情行：不是帧，但是最有信息量的「错误是什么」来源
            e_lines.append(error_match.group(1))
            continue
        # 原生异常尾行候选：整行长得像『异常类名(: 说明)』才收
        if _NATIVE_EXC_RE.match(line):
            native_exc = line

    # error_line 取值优先级：pytest 的 E 行（pytest 输出下更精确）> 原生尾行
    if e_lines:
        return TracebackInfo(targets=targets, error_line=e_lines[-1], raw_frames=raw_frames)
    # 无 E 行时回退原生异常尾行；两者都没有则留空串（调用方按无异常处理）
    return TracebackInfo(targets=targets, error_line=native_exc, raw_frames=raw_frames)
