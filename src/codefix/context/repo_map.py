"""用 ast 生成仓库 .py 文件的类/函数签名大纲（规格 §8.4 第 2 条，无 RAG）。

架构位置：本模块属于 context/ 上下文构建层。上游是 context/manager.py（取
大纲塞进 ContextBundle.repo_map）；下游只读文件系统与标准库 ast。本模块的
文件收集器 _iter_py_files 同时被 context/symbol_graph.py 复用，保证两个模块
看到同一份「仓库文件清单」。

依赖边界：仅依赖标准库（ast / os / pathlib）；禁止依赖 store/（架构红线，
规格 §16.3）；禁止任何向量/语义索引（规格 §1.3 无 RAG 红线）。

关键概念：
    - 「仓库大纲 repo_map」：每个 .py 文件渲染成『路径 + 顶层类/函数签名 +
      方法签名』的纯文本块。它是 RAG 索引的结构性替代：不做语义嵌入，只做
      语法级摘要——LLM 看大纲就知道「有哪些文件、每个文件定义了什么」，
      不必把全仓库塞进提示词。
    - 「确定性输出」：文件按路径排序、签名按行号排序——同样的仓库永远生成
      同样的大纲，保证不同 Run 之间的上下文可复现、可回放比对。
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

# 不进大纲的目录名（精确匹配）：虚拟环境/版本库/字节码缓存/前端依赖/运行时产物。
# 来源：交付契约规定（.venv/.git/__pycache__/node_modules/data）。
_SKIP_DIRS = frozenset({".venv", ".git", "__pycache__", "node_modules", "data"})

# 单文件大纲截断行数（含『## 路径』头行），单位：行。来源：交付契约规定。
_MAX_LINES_PER_FILE = 40


def _iter_py_files(repo_root: Path) -> list[Path]:
    """收集仓库内全部 .py 文件（跳过依赖/缓存目录），返回排序后的确定序列。

    build_repo_map 与 build_symbol_graph 都以此为准——两处若各写一套遍历规则，
    「大纲里有、图里没有」的不一致会让扩展跳数失真，所以集中在一个函数。

    Args:
        repo_root: 仓库根目录（Path 形态；相对路径按进程工作目录解析）。

    Returns:
        排序后的 .py 文件绝对路径列表（排序保证输出确定性）；仓库不存在或
        没有 .py 文件时返回空列表，不抛错。

    Raises:
        无。目录不可读等异常由 os.walk 自身吞掉（yield 该目录为空）。

    Side Effects:
        无（只读遍历，不修改任何文件）。

    Example:
        >>> _iter_py_files(Path("nonexistent-repo"))
        []
    """
    files: list[Path] = []
    # os.walk 自顶向下遍历；对 dirnames 原地裁剪即可让 walk 不再下钻被剪目录
    for dirpath, dirnames, filenames in os.walk(repo_root):
        # 跳过依赖与缓存目录：它们体积大且与修复任务无关，进大纲只会稀释信号
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for name in filenames:
            # 只收 Python 源文件：本项目只支持 Python 仓库（规格 §1.3）
            if name.endswith(".py"):
                files.append(Path(dirpath) / name)
    # 排序换取确定性：同一仓库每次遍历产出相同顺序，上下文可复现
    files.sort()
    return files


def _signature(node: ast.AST) -> str:
    """把 FunctionDef/AsyncFunctionDef/ClassDef 节点渲染成一行签名文本。

    大纲的原子单元：让 LLM 不读全文就知道「这个文件定义了什么 callable」。
    参数用 ast.unparse 还原源码写法（含默认值与注解），比手拼更有信息量。

    Args:
        node: ast.walk 收集到的定义节点，三种之一（FunctionDef /
            AsyncFunctionDef / ClassDef）。

    Returns:
        一行签名文本，如 "def add(a, b)" / "async def run(self) -> int" /
        "class Calc:"；参数还原失败时退化为 "def name(...)"。

    Raises:
        无。ast.unparse 的任何失败都被捕获并降级。

    Side Effects:
        无。

    Example:
        >>> import ast
        >>> tree = ast.parse("def add(a, b):\\n    return a + b")
        >>> _signature(tree.body[0])
        'def add(a, b)'
    """
    # 类节点没有参数列表，单独渲染（冒号结尾对齐函数签名的阅读习惯）
    if isinstance(node, ast.ClassDef):
        return f"class {node.name}:"
    # async 函数需要显式标注：LLM 需要知道调用它是否要进事件循环
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    try:
        # ast.unparse 是 Python 3.9+ 官方源码还原器；极端参数形态可能失败
        args = ast.unparse(node.args)  # type: ignore[attr-defined]
        returns = node.returns  # type: ignore[attr-defined]
        ret = f" -> {ast.unparse(returns)}" if returns else ""
    except Exception:
        # 吞掉：签名渲染失败只损失可读性，降级为省略号参数即可，不影响流程
        args, ret = "...", ""
    return f"{prefix} {node.name}({args}){ret}"


def _outline_one(path: Path, rel: str) -> list[str]:
    """渲染单文件的大纲行（『## 路径』头 + 按行号排序的签名行）。

    build_repo_map 对每个文件调用一次；输出行数由调用方截到
    _MAX_LINES_PER_FILE（本函数不管总量，职责单一）。

    Args:
        path: 文件绝对路径。
        rel: 仓库相对路径（正斜杠形态），用作大纲头行——与 traceback_targets /
            符号图键保持同一种路径形态。

    Returns:
        大纲行列表；读失败/解码失败/语法失败时返回带『# <syntax error>』
        标注的两行，保证该文件在 repo_map 里仍可见（文件存在但解析不了
        本身就是一条线索）。

    Raises:
        无。所有读/解析异常都降级为标注输出。

    Side Effects:
        无（只读）。

    Example:
        >>> lines = _outline_one(Path("no-such-file.py"), "no-such-file.py")
        >>> lines[0]
        '## no-such-file.py'
    """
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        # 读失败/编码失败/语法失败都按同一降级处理：标注后跳过该文件大纲，
        # 绝不让单个坏文件中断整个仓库的索引构建
        return [f"## {rel}", "# <syntax error>"]
    lines: list[str] = [f"## {rel}"]
    entries: list[tuple[int, int, str]] = []
    # ast.walk 深度优先遍历整棵语法树：天然覆盖顶层函数、类方法与嵌套函数
    for node in ast.walk(tree):
        # 只收三类定义节点；其它节点（表达式/语句）对大纲没有贡献
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            entries.append((node.lineno, node.col_offset, _signature(node)))
    # 按行号还原阅读顺序；col_offset 作次键稳定排序（同行的兄弟定义）
    for lineno, col, sig in sorted(entries, key=lambda e: (e[0], e[1])):
        # 缩进由 col_offset 折算（Python 缩进单位 4）：顶层 1 级、方法 2 级、
        # 嵌套函数更深——大纲不用精确语法层级，只要能一眼看出包含关系
        indent = "  " * (col // 4 + 1)
        lines.append(f"{indent}L{lineno} {sig}")
    return lines


def build_repo_map(repo_root: str, max_files: int) -> str:
    """生成仓库大纲文本：每个 .py 文件一段『路径 + 类/函数签名』（规格 §8.4）。

    ContextManager.build_context 第 3 步调用：结果塞进 ContextBundle.repo_map，
    并把『## 路径』头行的顺序当作最低优先级的候选文件补足来源。

    Args:
        repo_root: 仓库根目录路径（str；相对路径按进程工作目录解析）。
        max_files: 大纲最多收录的文件数，单位：个；来源
            settings.context.repo_map_max_files（默认 200），由调用方传入。

    Returns:
        多行文本：文件之间空一行分隔，单文件最多 _MAX_LINES_PER_FILE=40 行
        （含『## 路径』头行；超出部分整段丢弃——大纲只需要概貌不需要全文）。
        语法解析失败的文件标注『# <syntax error>』后跳过。仓库无 .py 文件
        时返回空串，不抛错。

    Raises:
        无。单个文件的任何失败都已在 _outline_one 内降级。

    Side Effects:
        无（只读遍历整个仓库的 .py 文件；大仓库耗时随文件数线性增长）。

    Example:
        >>> text = build_repo_map("./nonexistent-repo", 200)
        >>> text
        ''
    """
    blocks: list[str] = []
    # 文件清单按路径排序（_iter_py_files 内保证），截断头部 max_files 个：
    # 截断单位是「文件数」，来源 settings.context.repo_map_max_files
    for path in _iter_py_files(Path(repo_root))[: max(max_files, 0)]:
        # 相对路径统一正斜杠形态：与 traceback_targets / 符号图键一致
        rel = path.relative_to(repo_root).as_posix()
        # 单文件截 40 行：含头行；截头不截尾是错误方向（头行是身份标识），
        # 因此对「头行 + 签名行」整体取前 40 行
        lines = _outline_one(path, rel)[:_MAX_LINES_PER_FILE]
        blocks.append("\n".join(lines))
    # 文件之间空一行分隔：让 LLM/人眼能快速定位每个文件的边界
    return "\n\n".join(blocks)
