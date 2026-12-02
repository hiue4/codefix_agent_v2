"""构建仓库 import 符号图并从 traceback 目标 BFS 扩展（规格 §8.4 第 3 条，无 RAG）。

架构位置：本模块属于 context/ 上下文构建层。上游是 context/manager.py 的
ContextManager.build_context（用图扩展候选文件集）；下游复用本包
repo_map._iter_py_files 的文件清单，保证「大纲与图看到同一个仓库」。

依赖边界：仅依赖标准库（ast / pathlib）；禁止依赖 store/（架构红线，
规格 §16.3）；禁止任何 embedding/向量相似度（规格 §1.3——「相关文件」只能
靠 import 结构关系推导，不许算语义距离）。

关键概念：
    - 「符号图」：文件 → 它 import 的仓库内其它 .py 文件的邻接表。它编码的
      是**结构耦合**：改 a.py 时，import 它的 b.py 与它 import 的 c.py 都
      是修复时最可能要看的文件。这是向量检索「找语义相近文件」的结构性替代。
    - 「BFS 扩展闭包」：expand_from 从 traceback 目标文件出发走 hops 跳，
      得到「与出错文件有 import 亲缘关系」的文件闭包；保序（targets 在前、
      逐跳邻居在后）让调用方可以直接当优先级队列用。
"""

from __future__ import annotations

import ast
from pathlib import Path

from codefix.context.repo_map import _iter_py_files


def _candidate_paths(base_dirs: list[Path], module: str) -> list[Path]:
    """把点分模块名展开为各基准目录下的候选文件路径（两种模块形态）。

    一个模块名可能对应『mod.py 文件』或『mod/ 包（__init__.py）』两种形态，
    import 语句本身不区分——两个候选都生成，交给调用方按存在性筛。

    Args:
        base_dirs: 基准目录列表（仓库根 / 当前文件所在包目录），按解析优先
            级排列；同一模块在多个基准下都生成候选。
        module: 点分模块名（如 "a"、"pkg.sub"）；已是文件名形态（带后缀）
            时原样使用。

    Returns:
        候选绝对路径列表（每个基准目录 2 个：mod.py 与 mod/__init__.py）；
        不做存在性检查（调用方用仓库文件索引筛命中）。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        >>> _candidate_paths([Path("repo")], "a")
        [WindowsPath('repo/a.py'), WindowsPath('repo/a/__init__.py')]
    """
    rel = Path(*module.split("."))
    out: list[Path] = []
    for base in base_dirs:
        # 形态 1：模块是文件（a.py）——『from a import f』的 a 通常是 a.py
        out.append(base / (rel if rel.suffix == ".py" else rel.with_suffix(".py")))
        # 形态 2：模块是包（a/__init__.py）——『from a import f』的 f 也可能
        # 是包级符号，此时 a 是目录
        out.append(base / rel / "__init__.py")
    return out


def _resolve_import_from(file: Path, root: Path, node: ast.ImportFrom) -> list[Path]:
    """把 from-import 语句解析为仓库内候选文件路径。

    相对导入（from .x import y）以「当前文件所在包目录」为基准逐点回退；
    绝对导入（from x import y）先按仓库根（平铺布局）解析、再按本包目录
    （嵌套布局的隐式相对风格）解析——两个基准都试，命中与否交给上层索引。

    Args:
        file: 正在解析的文件绝对路径。
        root: 仓库根绝对路径。
        node: ast.ImportFrom 节点（level>0 为相对导入；module 可能为空，
            见『from . import x』形态）。

    Returns:
        候选路径列表（可能含仓库外路径，调用方按索引筛掉）。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        >>> # 完整示例见 build_symbol_graph；此处示意相对导入形态
        >>> import ast
        >>> node = ast.parse("from . import a").body[0]
        >>> _resolve_import_from(Path("repo/pkg/mod.py"), Path("repo"), node)
        [WindowsPath('repo/pkg/a.py'), WindowsPath('repo/pkg/a/__init__.py')]
    """
    # 相对导入：level=1 对应本包目录（file.parent），每多一个点往上退一层
    if node.level > 0:
        base = file.parent
        # level-1 次「上退」：level=1 零次（本包）、level=2 一次（父包）……
        for _ in range(node.level - 1):
            base = base.parent
        if node.module:
            # 『from .x.y import z』：点分模块名在 base 下展开
            return _candidate_paths([base], node.module)
        # 『from . import x』：module 为空，names 里的名字才可能是模块
        out: list[Path] = []
        for alias in node.names:
            out.extend(_candidate_paths([base], alias.name))
        return out
    # 绝对导入：仓库根优先（平铺布局的 import a → root/a.py），
    # 本包目录次之（旧式隐式相对导入风格），两个基准都生成候选
    if node.module:
        return _candidate_paths([root, file.parent], node.module)
    # level=0 且 module 为空（『from import』）语法上不存在，防御性返回空
    return []


def _resolve_import(file: Path, root: Path, node: ast.Import) -> list[Path]:
    """把 import 语句（import x / import pkg.mod）解析为仓库内候选路径。

    Args:
        file: 正在解析的文件绝对路径。
        root: 仓库根绝对路径。
        node: ast.Import 节点（alias.name 为点分模块名）。

    Returns:
        候选路径列表；每个 alias 在「仓库根 + 本包目录」两个基准下各展开。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        >>> import ast
        >>> node = ast.parse("import a").body[0]
        >>> _resolve_import(Path("repo/b.py"), Path("repo"), node)  # doctest: +SKIP
        [WindowsPath('repo/a.py'), WindowsPath('repo/a/__init__.py'),
         WindowsPath('repo/a.py'), WindowsPath('repo/a/__init__.py')]
    """
    out: list[Path] = []
    for alias in node.names:
        # import x 也可能指本包内模块（Python2 时代的隐式相对导入残留风格），
        # 与绝对解析同理两个基准都试，标准库（os 等）两个基准都不会命中
        out.extend(_candidate_paths([root, file.parent], alias.name))
    return out


def build_symbol_graph(repo_root: str) -> dict[str, set[str]]:
    """构建符号图：文件 → 它 import 的仓库内其它 .py 文件集合。

    ContextManager.build_context 第 4 步调用；图键与值都是仓库相对正斜杠
    路径，与 traceback_targets / repo_map 头行同形态，三方可直接互查。

    Args:
        repo_root: 仓库根目录路径（str）。

    Returns:
        邻接表 dict[相对路径, set[相对路径]]；语法解析失败的文件不出现在键中
        （拿不到可信 import 信息），但其它文件仍可指向它。仓库无 .py 文件
        时返回空 dict，不抛错。

    Raises:
        无。读/解码/解析失败一律跳过该文件。

    Side Effects:
        无（只读遍历 + ast 解析全仓库 .py；耗时随文件数线性增长）。

    Example:
        >>> graph = build_symbol_graph("./nonexistent-repo")
        >>> graph
        {}
    """
    root = Path(repo_root)
    files = _iter_py_files(root)
    # 「绝对路径 → 仓库相对键」索引：import 解析出的候选路径在此 O(1) 查命中，
    # 只有命中索引的边才收——标准库/三方库模块自然落空，图保持仓库内闭合
    index: dict[Path, str] = {}
    for p in files:
        try:
            index[p.resolve()] = p.relative_to(root).as_posix()
        except (OSError, ValueError):
            # resolve 失败（符号链接异常等）极罕见：该文件不参与图构建
            continue
    graph: dict[str, set[str]] = {}
    for p in files:
        try:
            rel = p.relative_to(root).as_posix()
            source = p.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
            # 读/解码/语法失败拿不到可信 import 信息：跳过该文件（不出键），
            # 不让单个坏文件炸掉整张图
            continue
        # 该文件的全部仓库内 import 目标（先收集，写入前剔除自引用）
        deps: set[str] = set()
        # ast.walk 覆盖函数内/条件分支内的局部 import——运行到才 import 的
        # 依赖同样算结构耦合，不遗漏
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                candidates = _resolve_import_from(p, root, node)
            elif isinstance(node, ast.Import):
                candidates = _resolve_import(p, root, node)
            else:
                # 非 import 节点（绝大多数）：快速跳过，省一次类型判断开销
                continue
            for cand in candidates:
                try:
                    hit = index.get(cand.resolve())
                except OSError:
                    # 候选含非法字符等极端形态：当作无命中跳过
                    hit = None
                # 只收仓库内真实命中的边；自引用（import 自己）无信息量剔除
                if hit and hit != rel:
                    deps.add(hit)
        graph[rel] = deps
    return graph


def expand_from(targets: list[str], graph: dict[str, set[str]], hops: int) -> list[str]:
    """从 traceback 目标文件 BFS 扩展 hops 跳，返回保序的相关文件闭包。

    「相关」同时看两个方向：我 import 的文件（graph 正向边）与 import 我的
    文件（现场反转的反向边）——改一个文件时上下游都值得看，只走单方向会漏。

    Args:
        targets: 起始文件列表（仓库相对正斜杠路径；与 graph 键同形态）。
        graph: build_symbol_graph 产出的正向邻接表（本函数内部现场求反向边，
            不要求调用方另建反向图）。
        hops: 扩展跳数上限，单位：跳；来源 settings.context.working_set_expand_hops
            （默认 2），由调用方传入。0 或负数 = 不扩展，只返回去重后的 targets。

    Returns:
        保序闭包列表：targets 按传入顺序在前，扩展邻居按 BFS 发现顺序（每跳
        内按路径名排序保证确定性）追加在后；起点去重。targets 为空时返回空。

    Raises:
        无。graph 里查不到的 target 原样保留（它仍是候选，只是没有邻居）。

    Side Effects:
        无（纯函数；graph 不被修改）。

    Example:
        >>> graph = {"b.py": {"a.py"}}
        >>> expand_from(["a.py"], graph, hops=1)
        ['a.py', 'b.py']
    """
    # 反向邻接表：k import v ⟺ 反向 v 被 k import；一次倒扫建成，BFS 内复用
    rev: dict[str, set[str]] = {}
    for src, dsts in graph.items():
        for dst in dsts:
            # setdefault 首见建键：反向边的值集合形态与正向一致
            rev.setdefault(dst, set()).add(src)

    result: list[str] = []
    seen: set[str] = set()
    frontier: list[str] = []
    # 起点登记：去重保序（同一文件被多个栈帧指向时只记首个位置）
    for t in targets:
        if t not in seen:
            seen.add(t)
            result.append(t)
            frontier.append(t)

    # 逐跳扩展：range(max(hops, 0)) 把负数 hops 归零（不扩展语义）
    for _ in range(max(hops, 0)):
        next_frontier: list[str] = []
        # 当前层的全部节点先处理完再进入下一层：标准层序 BFS，保证「跳数」语义
        for node in frontier:
            # 邻居 = 正向（我 import 谁）∪ 反向（谁 import 我）；排序换取
            # 确定性——同一图同一入参永远产出同一顺序
            neighbors = sorted(graph.get(node, set()) | rev.get(node, set()))
            for nb in neighbors:
                # 已见过的跳过：闭包语义是「每个文件至多出现一次」
                if nb not in seen:
                    seen.add(nb)
                    result.append(nb)
                    next_frontier.append(nb)
        # 本层没有新节点则提前终止：更远的跳也不会有任何发现
        if not next_frontier:
            break
        frontier = next_frontier
    return result
