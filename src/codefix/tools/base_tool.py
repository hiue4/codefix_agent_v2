"""工具抽象基类与公共基础设施——tools/ 模块的根契约（规格 §8.2 / §8.3）。

架构位置：本模块属于 tools/ 模块的公共基座，上游是 registry.py、native/ 下全部
原生工具、mcp_adapter.py 与 core/agents/roles.py（按角色过滤工具 schema），以及
本包 __init__.py 的 build_registry 工厂；下游只依赖 core/types.py（ToolResult）
与 core/settings.py（Settings）。沙箱实现（codefix.sandbox 包）由并行 Agent 开发，
本模块运行时绝不 import 它，只消费构造函数注入的鸭子类型对象。

依赖边界：允许依赖标准库与 codefix.core.types / codefix.core.settings；
禁止运行时 import codefix.sandbox（TYPE_CHECKING 块例外——仅供类型检查器解析
注解，运行时该块不执行）；禁止依赖 LangGraph / LangChain（LangChain 适配只输出
schema dict，执行统一走 ToolRegistry.execute，不得绕过 Guard + 审批 + 沙箱约束）。

关键概念：
    - 「鸭子类型沙箱（SandboxLike）」：任何具备 run(command, *, cwd, timeout)
      方法的对象都可作为沙箱注入；运行时不做 isinstance 检查。集成层把
      codefix.sandbox.create_sandbox(...) 的产物传给 build_registry 即完成接线，
      两模块之间零 import 耦合（本模块只认方法签名，不认类）。
    - 「路径越界兜底」：所有工具参数路径 resolve() 后强制校验落在仓库根内，
      越界抛 PathEscapeError 并转 ok=False 的 ToolResult。主防线在 Guard
      （规格 §8.8 第 2 条），本层是防「Guard 被绕过 / 配置失误」的最后兜底。
    - 「头部优先截断」：超长输出保留前 2/3 + 截断标记 + 尾部 1/3——traceback
      的关键栈帧靠近头部、pytest 汇总行在尾部，两端都保留才不丢关键信息。
    - 「OpenAI function-calling schema」：喂给 LLM 的工具描述统一为
      {"type": "function", "function": {"name", "description", "parameters"}}，
      parameters 即各工具的 input_schema（JSON Schema object 格式）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from codefix.core.settings import Settings
from codefix.core.types import ToolResult

if TYPE_CHECKING:
    # 仅供类型检查器（mypy/pyright）解析下方注解：沙箱实现由并行 Agent 开发中，
    # 运行时绝不 import 本块内任何名字（见模块 docstring 依赖边界）。
    from codefix.sandbox import Sandbox


class CommandResultLike(Protocol):
    """沙箱命令执行结果的鸭子类型（真实实现为 codefix.sandbox.CommandResult）。

    职责一句话：约束工具层访问命令结果所需的最小属性面。
    关键属性：ok 是否成功；exit_code 退出码（None 表示沙箱没能启动命令）；
    stdout / stderr 两股输出；timed_out 是否超时；duration_ms 耗时（毫秒）。
    生命周期：每次 sandbox.run 产出一个新实例，随单次工具调用消费后丢弃。
    并发与可变状态：协议假定实例不可变（值对象），跨线程读取无需加锁。
    """

    ok: bool
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: int


class SandboxLike(Protocol):
    """沙箱鸭子类型协议（真实实现为 codefix.sandbox.Sandbox）。

    职责一句话：约束「能在受控环境下执行一条命令」的最小接口面。
    关键属性：仅一个 run 方法（见下）；不要求 name / available 等附加属性，
    工具层不依赖它们，保持注入对象的自由度。
    生命周期：由集成层经 build_registry(sandbox=...) 注入，随一次 Run 存活；
    绑定了仓库根路径，跨仓库不可复用（AgentRunner 每个任务重建一套工具）。
    并发与可变状态：协议不规定实现是否线程安全；本模块所有工具假定单线程
    串行调用（LangGraph 节点按拓扑顺序执行）。
    """

    def run(self, command: str, *, cwd: str, timeout: int = 120) -> CommandResultLike:
        """在 cwd 下执行 command，受 timeout（秒）约束并返回命令结果。

        协议方法存根（方法体为 ...，运行时从不执行）：真实实现是
        codefix.sandbox.Sandbox.run，本协议只约束工具层依赖的最小签名。

        Args:
            command: 完整命令字符串（可含 shell 语法；命令白/黑名单由
                Guard 层判定，不属本接口职责）。
            cwd: 期望工作目录；实现应自行夹紧到仓库内（越界回仓库根）。
            timeout: 超时上限，单位秒（默认 120；到点杀整个进程树）。

        Returns:
            CommandResultLike：ok / exit_code / stdout / stderr / timed_out /
            duration_ms 六字段结果对象——失败一律以结果（而非异常）上抛。
        """
        ...


def _sandbox_satisfies_protocol(sandbox: Sandbox) -> SandboxLike:
    """静态兼容性锚点：让类型检查器验证真实 Sandbox 满足 SandboxLike 协议。

    一段话总述：本函数运行时从不被调用（调用它也是无害的恒等函数）；它存在的
    唯一目的是给 mypy/pyright 一个静态证据位——codefix.sandbox 接上后，若其
    run 签名与本协议漂移，类型检查会在这一行报错，而不是等到集成期才发现。

    Args:
        sandbox: 真实沙箱实例（仅类型检查期可见的类型，运行时该名字不存在）。

    Returns:
        同一实例，类型收窄为 SandboxLike（恒等转换，无任何运行时行为）。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        无（静态锚点，不参与运行时调用链）。
    """
    return sandbox


class Tool(ABC):
    """Agent 可调用原子能力的抽象基类（规格 §8.2 的核心契约）。

    职责一句话：定义所有工具（原生 + MCP 适配）共有的名字、描述、参数
    schema、审批标记与执行入口。
    关键属性：name 注册名（原生工具无命名空间；MCP 工具注册键带 server 前缀）；
    description 给 LLM 看的一句话用途说明；input_schema JSON Schema object
    格式的参数描述；requires_approval 危险标记（True 时 Guard 第 4 级判
    NEED_APPROVAL，规格 §8.8 第 5 条），默认 False。
    生命周期：由 build_registry 按任务仓库实例化，随 Run 存活；每次 run 调用
    互相独立，不维护跨调用状态。
    并发与可变状态：实现类假定单线程串行调用；不得在实例上缓存可变的
    跨调用状态（避免 LangGraph 断点恢复后读到脏数据）。
    """

    name: str
    description: str
    input_schema: dict
    # 危险工具标记：True → Guard 判 NEED_APPROVAL → interrupt 挂起等人工决策
    requires_approval: bool = False

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        """执行工具；参数由 LLM 按 input_schema 生成。

        一段话总述：所有工具的唯一执行入口，由 ToolRegistry.execute 经
        tool.run(**args) 调入；实现必须把可预期失败转 ok=False 的 ToolResult
        （错误观察供反思节点消费），不可预期的异常则交给 registry 兜底捕获。

        Args:
            **kwargs: LLM 生成的工具参数原样展开（各工具自行校验类型与缺失）。

        Returns:
            ToolResult：ok/output/error/meta 四字段；output 必须已按
            settings.agent.max_output_chars 截断。

        Raises:
            无契约要求（异常应转 ok=False；漏掉的异常由 registry.execute 捕获）。

        Side Effects:
            由具体工具定义（读文件 / 写文件 / 起子进程等）。

        Example:
            无（抽象方法）。
        """


class PathEscapeError(Exception):
    """路径越界错误：目标路径 resolve() 后不在仓库根内（工具层兜底拦截）。

    职责一句话：把「路径穿越尝试 / 越界符号链接 / 仓库外绝对路径」统一为
    一个可捕获的信号，由各工具转成 error="路径越界: ..." 的 ToolResult。
    关键属性：message 已含原始路径与解析后路径，直接可读。
    生命周期：抛出即被最近的工具 run() 捕获并消费，短命对象。
    并发与可变状态：不可变值对象。
    """


# 截断标记：两端保留策略的分隔符，长度计入截断预算（见 truncate_output）
_TRUNCATION_MARKER = "\n...[truncated]...\n"


def truncate_output(text: str, max_chars: int) -> str:
    """按「前 2/3 + 截断标记 + 尾部 1/3」策略截断超长文本。

    一段话总述：所有工具输出的唯一截断入口，调用方是各工具 run() 的收尾
    处与 MCP 适配器；预算来自 settings.agent.max_output_chars（默认 8000，
    规格 §9），防止单条观察撑爆 LLM 上下文。

    Args:
        text: 原始输出文本（可能数万行，如 pytest 全量输出）。
        max_chars: 截断预算（字符数）；非正值视为「不截断」，由调用方保证
            传入合法配置值。

    Returns:
        不超预算时原样返回；超预算时返回「前 2/3 + 截断标记 + 尾部 1/3」，
        总长恰为 max_chars。选 2/3:1/3 而不是对半分，是因为 traceback 关键
        栈帧在头部、结论汇总行在尾部，头部信息密度通常更高。

    Raises:
        无（纯函数）。

    Side Effects:
        无。

    Example:
        >>> len(truncate_output("a" * 300, 100)) == 100
        True
    """
    # 预算非正：视为调用方关闭截断（防御性策略，正常配置不会出现）
    if max_chars <= 0:
        return text
    # 不超预算：原样返回，最常见的快路径
    if len(text) <= max_chars:
        return text
    # 预算小到连标记都放不下：退化为头部硬截断，保证返回值不超预算
    if max_chars <= len(_TRUNCATION_MARKER):
        return text[:max_chars]
    # 标记占掉的部分从预算中扣除，剩余按 2:1 分配给头尾
    body = max_chars - len(_TRUNCATION_MARKER)
    head = body * 2 // 3
    tail = body - head
    return text[:head] + _TRUNCATION_MARKER + text[len(text) - tail :]


def merge_stdout_stderr(stdout: str, stderr: str) -> str:
    """把 stderr 逐行加 [stderr] 前缀后拼接到 stdout 尾部。

    一段话总述：命令类工具（run_command / run_tests / git_*）的输出合并
    约定——LLM 只看一段文本，靠前缀区分两股流（stderr 往往含 traceback 与
    pytest 的失败详情，不能丢弃）。

    Args:
        stdout: 命令标准输出原文。
        stderr: 命令标准错误原文。

    Returns:
        合并后单段文本：stderr 每行加 "[stderr] " 前缀；stdout 为空时不产生
        开头空行，stderr 为空时直接返回 stdout。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        >>> merge_stdout_stderr("ok", "boom")
        'ok\\n[stderr] boom'
    """
    # stderr 为空：快路径直接返回，避免无意义的拼接
    if not stderr:
        return stdout
    # 每行独立加前缀：行粒度标注让 LLM 能区分两股流的边界
    tagged = "\n".join(f"[stderr] {line}" for line in stderr.splitlines())
    # stdout 为空时直接给 stderr 块，避免开头多一个空行
    return f"{stdout}\n{tagged}" if stdout else tagged


def resolve_repo_path(repo_root: Path, path: str) -> Path:
    """把工具参数里的路径解析为仓库内绝对路径，越界即抛 PathEscapeError。

    一段话总述：所有原生工具的路径入口统一走本函数，实现规格 §12 第 3 条
    「所有文件路径 resolve() 后必须在仓库内」的工具层兜底（主防线在
    Guard 的路径检查）。

    Args:
        repo_root: 仓库根目录（调用方应传入已 resolve() 的绝对路径）。
        path: 工具参数原始值；相对路径以仓库根为基。Path 的 `/` 拼接语义是
            「右操作数为绝对路径时整体替换」，因此绝对路径输入也走同一行
            代码，但 resolve 后必须仍落在仓库内。

    Returns:
        resolve() 后的绝对路径——符号链接已展开，意味着指向仓库外的符号
        链接也会被正确拒绝（保守安全）。

    Raises:
        PathEscapeError: 路径 resolve() 后不在仓库根内（含 ../ 穿越、绝对
            路径指向他处、越界符号链接三种情形）。

    Side Effects:
        无（resolve() 只做路径查询，不创建任何文件）。

    Example:
        >>> resolve_repo_path(Path("/repo"), "src/a.py").name
        'a.py'
    """
    # 拼接语义：绝对路径替换整体、相对路径接在仓库根后——两种输入统一处理
    target = (repo_root / path).resolve()
    # is_relative_to 是唯一安全判定：仓库根本身与全部子路径都合法
    if not target.is_relative_to(repo_root):
        raise PathEscapeError(f"路径越界: {path}（解析后 {target} 不在仓库 {repo_root} 内）")
    return target


def command_result_to_tool_result(
    result: CommandResultLike,
    *,
    max_output_chars: int,
    error_prefix: str = "命令",
) -> ToolResult:
    """把沙箱 CommandResult（鸭子属性访问）转成统一 ToolResult。

    一段话总述：run_command / run_tests 共用的结果转换约定——合并 stderr、
    截断输出、meta 填 exit_code / duration_ms / timed_out；退出码即成败
    （测试即奖励），不做任何输出内容的猜测性解析。

    Args:
        result: sandbox.run 的返回值（鸭子类型：只读六个属性，见 CommandResultLike）。
        max_output_chars: 输出截断预算（settings.agent.max_output_chars）。
        error_prefix: 错误消息前缀（run_command 用「命令」、run_tests 用
            「测试」），让观察文本一眼可辨来源。

    Returns:
        timed_out → ok=False，error 带「执行超时」；exit_code 为 None（沙箱
        没能启动命令）→ ok=False；否则 ok =（exit_code == 0），非零时 error
        带「失败（退出码 N）」但 output 保留全部输出供反思分析。

    Raises:
        无（属性缺失按缺省值处理，防御性兜底）。

    Side Effects:
        无。

    Example:
        无（依赖沙箱返回对象，见 run_command.run 的调用处）。
    """
    # 合并两股流：stderr 加 [stderr] 前缀行（见 merge_stdout_stderr 说明）
    output = merge_stdout_stderr(result.stdout, result.stderr)
    # getattr 兜底：假沙箱/未来沙箱缺字段时不炸，按保守缺省处理
    timed_out = bool(getattr(result, "timed_out", False))
    exit_code: int | None = getattr(result, "exit_code", None)
    duration_ms = int(getattr(result, "duration_ms", 0) or 0)
    meta: dict[str, Any] = {
        "exit_code": exit_code,
        "duration_ms": duration_ms,
        "timed_out": timed_out,
    }
    # 超时优先判定：超时时退出码可能不可信（进程被杀）
    if timed_out:
        return ToolResult(
            ok=False,
            output=truncate_output(output, max_output_chars),
            error=f"{error_prefix}执行超时",
            meta=meta,
        )
    # exit_code 为 None：沙箱层没能启动命令（如命令不存在），是环境问题
    if exit_code is None:
        return ToolResult(
            ok=False,
            output=truncate_output(output, max_output_chars),
            error=f"{error_prefix}未能执行（沙箱未返回退出码）",
            meta=meta,
        )
    # 常规路径：退出码即成败；失败时 output 仍完整带回（traceback 在里面）
    ok = exit_code == 0
    error = "" if ok else f"{error_prefix}失败（退出码 {exit_code}）"
    truncated = truncate_output(output, max_output_chars)
    return ToolResult(ok=ok, output=truncated, error=error, meta=meta)


def function_schema(name: str, description: str, parameters: dict) -> dict:
    """构造 OpenAI function-calling 格式的工具 schema dict。

    一段话总述：registry.schemas() 与 to_langchain_tool 共用的唯一格式化
    函数——保证「喂给 LLM 的工具描述」在整个项目里只有一种形状。

    Args:
        name: 注册键（原生工具即工具名；命名空间工具形如 "server.tool"）。
        description: 给 LLM 看的用途说明（Tool.description）。
        parameters: JSON Schema object 格式的参数描述（Tool.input_schema）。

    Returns:
        {"type": "function", "function": {"name", "description", "parameters"}}。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        >>> function_schema("finish", "结束", {"type": "object"})["type"]
        'function'
    """
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


def to_langchain_tool(tool: Tool) -> dict:
    """把 Tool 转成 LangChain 可用的 OpenAI schema dict（不构造 Tool 对象）。

    一段话总述：LangChain 生态消费工具的桥位——刻意只返回 schema dict 而
    不构造 langchain_core.tools.Tool 实例，因为 LangChain Tool 自带可调用
    执行路径，会绕过 ToolRegistry.execute（即绕过 Guard + 审批 + 沙箱），
    违反规格 §8.2「执行仍统一走 ToolRegistry.execute」的硬约束。

    Args:
        tool: 任一 Tool 实现（原生或 MCP 适配）。

    Returns:
        OpenAI function-calling schema dict；执行时调用方应使用
        ToolRegistry.execute(tool.name, args) 而不是本返回值自身。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        >>> from codefix.tools.native.finish import FinishTool
        >>> to_langchain_tool(FinishTool(None))["function"]["name"]
        'finish'
    """
    return function_schema(tool.name, tool.description, tool.input_schema)


class BaseNativeTool(Tool):
    """原生工具公共基类：统一持有仓库根/沙箱/配置，集中路径兜底与截断。

    职责一句话：把「路径越界校验、输出截断、沙箱调用、越界错误转 ToolResult」
    四件每个工具都要做的事收进一处，子类只写业务逻辑。
    关键属性：repo_root 已 resolve 的仓库根 Path；sandbox 鸭子类型沙箱
    （SandboxLike，运行时零 import 耦合）；settings 全量配置对象。
    生命周期：build_registry 按任务仓库实例化，随 Run 存活，跨仓库不可复用。
    并发与可变状态：无跨调用可变状态；假定单线程串行调用。
    """

    name = ""
    description = ""
    input_schema: dict[str, Any] = {}

    def __init__(self, repo_root: str, sandbox: SandboxLike, settings: Settings) -> None:
        """初始化公共依赖。

        一段话总述：build_registry 对每个原生工具的统一构造调用；repo_root
        在此一次性 resolve 成绝对路径，后续所有路径校验都以它为锚。

        Args:
            repo_root: 任务仓库根目录（AgentRunner._prepare_for_task 按任务
                传入；相对路径以进程工作目录解析后固化）。
            sandbox: 沙箱鸭子类型对象（集成层注入 create_sandbox 的产物；
                测试注入手写假实现）。
            settings: 全量配置（工具只消费 agent.max_output_chars 与
                sandbox.command_timeout_seconds 两个字段）。

        Returns:
            无（构造器）。

        Raises:
            无（resolve 不抛业务异常）。

        Side Effects:
            在实例上固化三个依赖引用；不触碰文件系统。

        Example:
            无（见各子类构造示例）。
        """
        # resolve 固化：后续 _resolve 的越界判定全部以这个绝对路径为基准
        self.repo_root = Path(repo_root).resolve()
        self.sandbox = sandbox
        self.settings = settings

    def _resolve(self, path: str) -> Path:
        """解析并校验仓库内路径；越界抛 PathEscapeError。

        一段话总述：子类处理一切用户路径参数的统一入口——先解析到仓库内
        绝对路径再干活；越界异常由各子类 catch 转成 error="路径越界: ..." 的
        ToolResult（规格 §8.8 第 2 条的兜底语义）。

        Args:
            path: 工具参数原始路径（相对仓库根或仓库内绝对路径）。

        Returns:
            resolve 后的仓库内绝对路径。

        Raises:
            PathEscapeError: 解析结果不在仓库根内。

        Side Effects:
            无。

        Example:
            无（见各工具 run 的调用处）。
        """
        return resolve_repo_path(self.repo_root, path)

    def _rel(self, target: Path) -> str:
        """把仓库内绝对路径转成相对仓库根的正斜杠路径。

        一段话总述：diff 头（a/ b/ 前缀）与 meta["path"] 的统一展示格式；
        正斜杠保证 Windows 与 POSIX 产物一致。

        Args:
            target: _resolve 的产物（必在仓库内，否则 relative_to 会抛）。

        Returns:
            形如 "src/codefix/tools/base_tool.py" 的相对路径；仓库根本身
            返回 "."。

        Raises:
            ValueError: target 不在仓库内（调用方传 _resolve 产物时不会发生，
            防御性兜底）。

        Side Effects:
            无。

        Example:
            无（纯路径字符串变换）。
        """
        return target.relative_to(self.repo_root).as_posix()

    def _truncate(self, text: str) -> str:
        """按 settings.agent.max_output_chars 截断（策略见 truncate_output）。

        一段话总述：子类收尾输出的统一截断入口，保证任何工具观察都不超过
        LLM 上下文预算。

        Args:
            text: 待截断原文。

        Returns:
            截断后文本（不超 max_output_chars）。

        Raises:
            无。

        Side Effects:
            无。

        Example:
            无（薄封装，见 truncate_output）。
        """
        return truncate_output(text, self.settings.agent.max_output_chars)

    def _escape_result(self, exc: PathEscapeError) -> ToolResult:
        """把路径越界异常转为统一的 ok=False 结果。

        一段话总述：各工具 catch PathEscapeError 后的标准出口——错误文案以
        「路径越界: ...」开头，与规格 §8.8 第 2 条的 Guard 拒绝文案对齐，
        让 Agent 在两条防线上看到同一种提示。

        Args:
            exc: _resolve 抛出的越界异常（message 已含解析详情）。

        Returns:
            ToolResult(ok=False, error=...)，output 为空——越界路径没有任何
            可展示的合法内容。

        Raises:
            无。

        Side Effects:
            无。

        Example:
            无（见各工具 run 的 except 分支）。
        """
        return ToolResult(ok=False, error=str(exc))


__all__ = [
    "BaseNativeTool",
    "CommandResultLike",
    "PathEscapeError",
    "SandboxLike",
    "Tool",
    "command_result_to_tool_result",
    "function_schema",
    "merge_stdout_stderr",
    "resolve_repo_path",
    "to_langchain_tool",
    "truncate_output",
]
