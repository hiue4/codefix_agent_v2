"""ContextManager：无 RAG 上下文构建器（规格 §8.4 的核心实现）。

架构位置：本模块属于 context/ 上下文构建层的门面。上游是 core/nodes.py 的
diagnose 节点（经 AgentRunner 组装后调用 build_context）与 reflect 前的提示
词组装处（调用 compact）；下游是本包的 traceback_parser / repo_map /
symbol_graph 三个纯函数模块与 core 契约层。

依赖边界：允许依赖标准库 + core/types.py + core/settings.py + 本包三个兄弟
模块；禁止依赖 store/（架构红线，规格 §16.3）、llm/、tools/、sandbox/——
本类不自己跑测试（test_runner 由 Runner 注入，内部经沙箱），保证沙箱约束
在注入方闭环，上下文层保持纯读。

关键概念：
    - 「先拿失败现场再干活」（规格 §5.1 diagnose 的存在意义）：build_context
      第一步就是跑一次失败测试，把输出解析成栈帧目标——上下文从「错误证据」
      出发逐级放宽（traceback → import 邻居 → repo_map 补足），而不是靠猜。
    - 「三级优先级 + 预算裁剪」：候选文件按优先级排序后顺序读入，字符预算
      （max_context_tokens×4）耗尽即停——停在哪，等价于从最低优先级尾部丢弃。
    - 「无 RAG 红线」（规格 §1.3）：全程只有 traceback 正则、AST 大纲与
      import 图三种结构性信号，任何相似度/embedding 计算不得出现。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from codefix.context.repo_map import build_repo_map
from codefix.context.symbol_graph import build_symbol_graph, expand_from
from codefix.context.traceback_parser import TracebackInfo, parse_traceback
from codefix.core.settings import Settings
from codefix.core.types import ContextBundle, Step, Task

# 单文件内容截断长度，单位：字符。来源：交付契约规定（与 settings.agent.
# max_output_chars 默认值 8000 一致，此处按契约取固定常量）。
_MAX_FILE_CHARS = 8000

# notes 存放失败测试输出的尾部长度，单位：字符。来源：交付契约规定。
_NOTES_TAIL_CHARS = 2000

# compact 单步一行摘要的截断长度，单位：字符。来源：交付契约规定。
_STEP_SUMMARY_CHARS = 200


def _render_step_line(step: Step, max_chars: int) -> str:
    """把一个 Step 渲染成一行『#N [state/tool] 摘要』文本。

    compact 与 memory/compressor 的规则回退共用同一套渲染约定（任务契约
    要求两处逻辑一致），本模块实现一份、compressor 侧镜像一份，均以
    『thought 优先、observation 兜底』保证一行摘要保住「这步做了什么」。

    Args:
        step: 轨迹步。
        max_chars: 摘要主体（不含 #N [state/tool] 前缀）的截断长度，
            单位：字符。

    Returns:
        单行文本（已压掉换行与连续空白，防止把「一行摘要」撑成多行）。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        >>> from codefix.core.types import Step
        >>> _render_step_line(Step(idx=0, state="execute", tool="run_tests",
        ...                        observation="1 failed"), 50)
        '#0 [execute/run_tests] 1 failed'
    """
    # 主体内容优先取思考（LLM 的意图最浓缩）；无思考的工具步取观察结果
    body = step.thought or step.observation or step.tool or ""
    # 压掉换行/连续空白：保证一行摘要真的是一行，行数可预测才好算预算
    body = " ".join(body.split())[:max_chars]
    # 工具步标 [state/tool]，非工具步（plan/reflect 等）只标 [state]
    head = f"#{step.idx} [{step.state}" + (f"/{step.tool}" if step.tool else "") + "]"
    return f"{head} {body}".rstrip()


class ContextManager:
    """无 RAG 上下文管理器——diagnose 节点的核心依赖（规格 §8.4）。

    关键属性（均私有，外部经方法交互）：
        _settings: 配置对象；消费 context.repo_map_max_files（大纲文件数
            上限）、context.working_set_expand_hops（符号图跳数）、
            context.max_context_tokens（×4 折算为字符预算）。
        _test_runner: 注入的测试执行函数，签名 (命令 str) → 输出 str；
            内部经 registry.execute("run_tests") 走沙箱，本类绝不直接
            subprocess——沙箱白名单/超时/截断约束在注入方闭环。
        _last_test_output: 最近一次失败测试的完整输出（build_context 写入），
            供上层读取作初诊记录与 WorkingMemory.last_test_output 的来源。
        _repo_root: 最近一次 build_context 的仓库根；expand_working_set 的
            契约签名不带 repo_root，只能在这里记住。

    生命周期：AgentRunner.create 每个 Run 构造一个实例；test_runner 注入后
    不可替换。本类不持有需要显式关闭的资源（文件句柄即开即关）。

    并发与可变状态：_last_test_output / _repo_root 是跨方法可变状态；LangGraph
    节点按图结构执行（同一 Run 内不并行写同一节点），单线程使用约定下安全，
    不做加锁。
    """

    def __init__(self, settings: Settings, test_runner: Callable[[str], str]) -> None:
        """保存配置与注入的测试执行函数。

        Args:
            settings: 全量配置对象（core/settings.Settings 实例）。
            test_runner: 测试执行函数：入参为测试命令字符串，返回完整输出
                字符串（失败现场的 stdout/stderr 合并文本）。由 Runner 注入，
                内部经 registry.execute("run_tests", ...) 走沙箱执行。

        Returns:
            无（构造器）。

        Raises:
            无。不在此处调用 test_runner（首次调用发生在 build_context）。

        Side Effects:
            仅写实例属性；不跑测试、不碰文件系统。

        Example:
            >>> mgr = ContextManager(settings, lambda cmd: "out")  # doctest: +SKIP
        """
        self._settings = settings
        self._test_runner = test_runner
        # 最近一次失败测试输出：build_context 写入，diagnose 之后可读
        self._last_test_output: str = ""
        # expand_working_set 契约签名不带 repo_root，故在 build_context 记住
        self._repo_root: str = ""

    def _to_repo_rel(self, path: str, root: Path) -> str:
        """把栈帧路径归一化为仓库相对正斜杠路径（越界路径原样保留）。

        traceback_targets / 符号图 / repo_map 头行三方必须用同一键形态才能
        互查；本函数负责把 pytest 输出里的「任意形态路径」拉到该形态。

        Args:
            path: parse_traceback 产出的路径（已统一正斜杠，可能是相对
                pytest rootdir 的相对路径，也可能是绝对路径）。
            root: 仓库根的**已 resolve** 绝对路径。

        Returns:
            仓库相对正斜杠路径（无 "./" 前缀）；绝对路径在仓库内则相对化，
            不在仓库内则原样返回（调用方按存在性/越界检查再过滤）。

        Raises:
            无。relative_to 失败被捕获并按「越界」处理。

        Side Effects:
            无。

        Example:
            >>> mgr = ContextManager.__new__(ContextManager)  # doctest: +SKIP
        """
        # 统一分隔符与前缀（parse 层已做一遍，这里防外部直接传原始路径）
        norm = path.replace("\\", "/").strip()
        while norm.startswith("./"):
            norm = norm[2:]
        p = Path(norm)
        # 绝对路径才需要相对化：pytest 在部分配置下输出绝对路径
        if p.is_absolute():
            try:
                # 相对化到仓库根；不在仓库内（site-packages 等）抛 ValueError
                norm = p.resolve().relative_to(root).as_posix()
            except ValueError:
                # 越界路径原样保留：是否可用交给调用方的越界过滤决定
                pass
        return norm

    def build_context(self, task: Task, repo_root: str) -> ContextBundle:
        """构建初诊上下文包：先跑失败测试，再按三级优先级收集文件。

        规格六步流程（§8.4）：① test_runner 拿失败现场 → ② parse_traceback
        提取目标 → ③ build_repo_map 大纲 → ④ 符号图扩展目标 ± 跳数得候选 →
        ⑤ 候选顺序读文件、按字符预算从最低优先级尾部裁 → ⑥ 组装 ContextBundle
        （notes 放失败输出尾部）。

        Args:
            task: 待修复任务（只用 task.test_command；repo_root 由入参给出，
                与 task.repo_path 允许不同——Runner 以入参为准）。
            repo_root: 仓库根目录路径（str；相对路径按进程工作目录解析）。

        Returns:
            ContextBundle：files = 候选文件内容（单文件截 8000 字符、总量
            截 context.max_context_tokens×4 字符）；repo_map = 仓库大纲；
            traceback_targets = 仓库内真实存在的栈帧目标；notes = 失败输出
            尾部 2000 字符。栈帧全解析失败时 targets 为空、候选退化为
            repo_map 首文件——保证不空手而归。

        Raises:
            透传 test_runner 抛出的任何异常（注入方负责沙箱兜底与截断）；
            本方法自身不因文件缺失/解析失败抛错。

        Side Effects:
            执行一次真实测试命令（副作用在注入的 test_runner 内）；写
            self._last_test_output 与 self._repo_root。

        Example:
            >>> bundle = mgr.build_context(task, "./repo")  # doctest: +SKIP
            >>> "calc.py" in bundle.files            # doctest: +SKIP
            True
        """
        # 记住仓库根：expand_working_set 契约签名不带 repo_root，只能在此存
        self._repo_root = repo_root
        root = Path(repo_root).resolve()
        # 第 1 步：先拿失败现场——这正是 diagnose 节点「先跑失败测试」本体；
        # 输出存实例属性供上层（Runner / WorkingMemory）读取
        self._last_test_output = self._test_runner(task.test_command)
        # 第 2 步：解析栈帧 → 目标文件；解析不出（空 targets）也是合法结果
        info: TracebackInfo = parse_traceback(self._last_test_output)
        targets: list[str] = []
        for raw in info.targets:
            rel = self._to_repo_rel(raw, root)
            # 只保留仓库内真实存在的 .py：pytest 自身栈帧（site-packages）对
            # 修复无参考价值，越界读取也违反路径沙箱精神（规格 §12.3）
            try:
                resolved = (root / rel).resolve()
                resolved.relative_to(root)
            except (OSError, ValueError):
                # resolve 失败或越界（site-packages / 已删除文件）：跳过
                continue
            if resolved.suffix != ".py" or not resolved.is_file():
                # 非 .py 或不存在：上下文只服务 Python 修复，剔除
                continue
            targets.append(rel)
        # 第 3 步：仓库大纲；文件数上限来源 settings.context.repo_map_max_files
        repo_map = build_repo_map(repo_root, self._settings.context.repo_map_max_files)
        # 第 4 步：符号图扩展（跳数来源 settings.context.working_set_expand_hops，
        # 默认 2）；expand_from 结果已含 targets 本身且保序
        graph = build_symbol_graph(repo_root)
        candidates: list[str] = expand_from(
            targets, graph, self._settings.context.working_set_expand_hops
        )
        # repo_map 首文件补足（最低优先级）：无 traceback 目标时它们是全部
        # 候选；有目标时它们垫在尾部，预算耗尽时先被丢
        for rel in re.findall(r"^## (\S+)$", repo_map, re.MULTILINE):
            # 未入候选才追加——补足路线绝不打乱前两级优先级顺序
            if rel not in candidates:
                candidates.append(rel)
        # 第 5 步：按优先级顺序读文件；预算 = max_context_tokens × 4 字符
        # （~4 字符/token 的保守折算，来源 settings.context.max_context_tokens）
        budget = self._settings.context.max_context_tokens * 4
        files: dict[str, str] = {}
        used = 0
        for rel in candidates:
            # 越界防护：候选理论上都在仓库内，这里再 resolve 一次防路径注入
            try:
                resolved = (root / rel).resolve()
                resolved.relative_to(root)
            except (OSError, ValueError):
                # 越界候选（外部绝对路径混入）：跳过而不是中断
                continue
            try:
                content = resolved.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                # 读失败（已删除/权限/编码）：跳过，上下文不因单文件失败中断
                continue
            # 单文件截断：8000 字符（_MAX_FILE_CHARS，交付契约规定）
            content = content[:_MAX_FILE_CHARS]
            # 超预算即停：候选按优先级排好，停下等价于「从最低优先级尾部丢」
            if used + len(content) > budget:
                break
            files[rel] = content
            used += len(content)
        # 第 6 步：组装；notes 放失败输出尾部 2000 字符（越新的信息越在尾部）
        return ContextBundle(
            files=files,
            repo_map=repo_map,
            traceback_targets=targets,
            notes=self._last_test_output[-_NOTES_TAIL_CHARS:],
        )

    def compact(self, history: list[Step], max_chars: int) -> str:
        """纯规则压缩轨迹历史（不调 LLM；token 紧张时的兜底路径）。

        与 memory/ContextCompressor 的 LLM 路线互为备份：本方法零依赖、零
        成本、永远可用；每步一行『#N [state/tool] 摘要』，超预算从最老的
        步丢（老步的结论通常已被后续步引用覆盖）。

        Args:
            history: 轨迹步列表（按步序；空列表返回空串）。
            max_chars: 输出字符预算，单位：字符；由调用方按当前剩余 token
                折算传入（本方法不做 token 估算）。

        Returns:
            压缩后的多行文本（每行一个 Step）；预算不足以容纳任何完整步时
            返回空串——宁可空也不给下游塞超预算文本。

        Raises:
            无。

        Side Effects:
            无（纯读 history）。

        Example:
            >>> mgr = ContextManager.__new__(ContextManager)  # doctest: +SKIP
            >>> mgr.compact([], 300)
            ''
        """
        lines: list[str] = []
        # 渲染顺序 = 步序（最老在前）：丢弃时 pop(0) 即「丢最老」
        for step in history:
            # 单步主体截 200 字符（_STEP_SUMMARY_CHARS，交付契约规定）
            lines.append(_render_step_line(step, _STEP_SUMMARY_CHARS))
        # 从最老的步丢：越老的步信息密度越低（结论已被后续步覆盖）
        while lines and len("\n".join(lines)) > max_chars:
            lines.pop(0)
        return "\n".join(lines)

    def expand_working_set(self, bundle: ContextBundle, changed_files: list[str]) -> ContextBundle:
        """把本轮新改的文件内容并入上下文包（已存在的不重读、新文件追加）。

        execute/record 轮次里 Agent 改了文件后调用本方法，让下一轮 decide
        的提示词里能看到改动后的最新内容（读旧内容会误导补丁上下文对不上）。

        Args:
            bundle: 现有上下文包（就地修改并原样返回同一对象）。
            changed_files: 本轮改动文件路径列表（仓库相对或绝对路径均可，
                按 _to_repo_rel 归一）。

        Returns:
            传入的同一 bundle（files 已更新）：已存在文件**不重读**（保持原
            优先级顺序与原内容策略），新文件按传入顺序追加到 files 末尾。

        Raises:
            RuntimeError: build_context 尚未调用过（_repo_root 为空，无从
                读文件）。

        Side Effects:
            就地修改 bundle.files（依赖 dict 保插入序，新键追加在尾部）；
            读 self._repo_root 下的文件内容。

        Example:
            >>> bundle = mgr.expand_working_set(bundle, ["c.py"])  # doctest: +SKIP
        """
        # 契约签名不带 repo_root：未初始化时宁可显式报错也不猜当前目录
        if not self._repo_root:
            raise RuntimeError("expand_working_set 需要先调用 build_context 获取仓库根")
        root = Path(self._repo_root).resolve()
        for raw in changed_files:
            rel = self._to_repo_rel(raw, root)
            # 已在上下文里的文件不重读：其内容早先已按优先级收集，重读会
            # 覆盖顺序语义（dict 同键赋值保持原位），也让「改动后内容」与
            # 「初诊内容」混在一处不可辨
            if rel in bundle.files:
                continue
            # 越界防护：与 build_context 同一安全标准（仓库内才读）
            try:
                resolved = (root / rel).resolve()
                resolved.relative_to(root)
            except (OSError, ValueError):
                # 越界/非法路径：跳过（写入越界文件本身已被 Guard 拦截）
                continue
            try:
                content = resolved.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                # 读失败（改后即删/编码异常）：跳过，不让单个坏路径打断扩展
                continue
            # 追加到末尾（dict 保插入序）：新文件天然处于最低优先级尾部
            bundle.files[rel] = content[:_MAX_FILE_CHARS]
        return bundle
