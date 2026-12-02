"""MCP 客户端适配层（可选能力，规格 §8.2）。

架构位置：本模块属于 tools/ 模块的可选扩展层，上游是 AgentRunner.create
（settings.mcp.enabled=true 时创建 MCPClientManager 并 register_into 主注册表）
与 Guard / 审批（适配出的工具 requires_approval=True，一律按危险工具走人工
审批）；下游经鸭子类型消费注入的 Settings，并延迟 import 第三方 mcp 包。

依赖边界：允许依赖标准库（asyncio / threading / sys / datetime）与
codefix.tools.base_tool / codefix.tools.registry / codefix.core.settings /
codefix.core.types；**禁止在模块顶层 import mcp**——一律放在函数体内延迟
导入（mcp 未安装或 enabled=false 时，本模块的 import 与调用完全不炸主流程，
这是规格 §8.2 的硬约束）；禁止 import codefix.sandbox。

关键概念：
    - 「延迟导入」：import mcp 全部发生在函数体内——mcp 是可选依赖
      （pip install 'codefix-agent[mcp]'），它的缺失绝不能影响工具主流程。
    - 「后台事件循环线程」：mcp 的 ClientSession 是 asyncio 对象且绑定创建
      它的事件循环，而工具执行（Tool.run → 本模块同步方法）生活在同步
      世界——因此把所有 MCP 会话放进一条专职后台线程的事件循环里，经
      asyncio.run_coroutine_threadsafe 桥接调用，每次调用带硬超时。
    - 「命名空间」：register_into 用 server 名做命名空间，注册键为
      f"{server}.{tool}"——外部工具名可能与原生工具撞名（比如都叫
      read_file），命名空间从注册层杜绝冲突。
    - 「保守审批」：MCP server 的能力面完全不受本项目控制（可能读写宿主
      文件系统），所以适配出的每个工具一律 requires_approval=True。
"""

from __future__ import annotations

import asyncio
import sys
import threading
from collections.abc import Coroutine
from datetime import timedelta
from typing import Any

from codefix.core.settings import Settings
from codefix.core.types import ToolResult
from codefix.tools.base_tool import Tool, truncate_output
from codefix.tools.registry import ToolRegistry

# 连接握手超时（秒）：stdio 服务器冷启动通常秒级，30s 上限防单个坏 server
# 挂死整个 build 流程（MCP 是可选能力，不该拖垮主流程的启动）
_CONNECT_TIMEOUT_S = 30

# 关闭会话等待（秒）：收尾最多等 10s，之后靠 daemon 线程与子进程回收兜底
_CLOSE_TIMEOUT_S = 10


def _mcp_available() -> bool:
    """探测 mcp 包是否已安装。

    一段话总述：MCPClientManager.connect_all 在触碰任何 mcp API 前的探测
    步骤——保证「mcp 未安装」降级为一条 stderr 警告而非 ImportError 崩溃。

    Args:
        无。

    Returns:
        已安装 True；未安装 False（不缓存探测结果，import 开销由
        sys.modules 字典天然吸收）。

    Raises:
        无（ImportError 被吞掉——这正是本函数存在的目的）。

    Side Effects:
        首次调用会把 mcp 包加载进 sys.modules（Python import 机制的自然行为）。

    Example:
        无（探测函数，见 connect_all 的调用处）。
    """
    try:
        # 函数内延迟导入：本模块顶层绝不携带第三方依赖（见模块 docstring）
        import mcp  # noqa: F401 —— 仅探测存在性，不使用其符号
    except ImportError:
        return False
    return True


class _LoopThread:
    """专职 asyncio 事件循环线程：MCP 会话的宿主与同步世界的桥。

    职责一句话：一条带独立事件循环的后台线程，让同步的 Tool.run 能安全
    驱动异步的 mcp ClientSession。
    关键属性：_loop 独立事件循环（绝不能复用主线程的——MCP 会话绑定创建
    它的 loop）；_thread daemon 线程（主进程退出不被卡住）。
    生命周期：MCPClientManager.connect_all 创建并 start；close() 停止回收；
    只要有连接存活就必须存在。
    并发与可变状态：run_coro 线程安全（asyncio.run_coroutine_threadsafe
    是标准库提供的跨线程提交原语）；close 只应被调用一次。
    """

    def __init__(self) -> None:
        """创建（但不启动）事件循环与线程。

        一段话总述：构造即准备；启动延迟到 start()，让调用方决定线程创建
        时机（见 connect_all 的「确实有 server 才创建」策略）。

        Args:
            无。

        Returns:
            无（构造器）。

        Raises:
            无。

        Side Effects:
            创建事件循环对象（未运转）与线程对象（未启动）。

        Example:
            无（内部设施，见 MCPClientManager）。
        """
        # 独立事件循环：MCP 会话绑定创建它的 loop，复用主线程 loop 会破坏
        # 会话生命周期（主线程 loop 可能已停或不存在）
        self._loop = asyncio.new_event_loop()
        # daemon=True：即使收尾卡死也不阻碍主进程退出（子进程随主进程回收）
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="mcp-loop", daemon=True
        )

    def start(self) -> None:
        """启动后台线程（事件循环开始运转）。

        一段话总述：connect_all 在确认确有 server 配置后才调用——避免为
        enabled=false 或零 server 的场景白起一条线程。

        Args:
            无。

        Returns:
            无。

        Raises:
            无（重复 start 由 thread 自身幂等性兜底）。

        Side Effects:
            后台线程开始运转并占用一个系统线程槽。

        Example:
            无（见 connect_all）。
        """
        self._thread.start()

    def run_coro(self, coro: Coroutine[Any, Any, Any], timeout_s: float) -> Any:
        """把协程投递到后台 loop 执行并同步等待结果。

        一段话总述：同步世界（Tool.run）驱动异步会话的唯一通道；带硬超时
        的等待保证 MCP 挂死时主流程可继续。

        Args:
            coro: 待执行的协程（调用后本方法接管其生命周期）。
            timeout_s: 硬超时秒数——超时抛 TimeoutError，协程仍留在后台
                loop 里（会话可能已脏，调用方应视本次调用失败）。

        Returns:
            协程的返回值。

        Raises:
            TimeoutError: 等待超时；其余异常原样透传（协程内抛了什么就是什么）。

        Side Effects:
            后台 loop 执行该协程的全部副作用。

        Example:
            无（见 _MCPConnection 的各方法）。
        """
        # run_coroutine_threadsafe：标准库的跨线程提交原语，返回 concurrent Future
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        # future.result 带超时：同步世界里的硬护栏
        return future.result(timeout_s)

    def close(self) -> None:
        """停止事件循环并回收线程。

        一段话总述：MCPClientManager.close 的最后一步——所有会话已先行关闭，
        这里只停 loop。

        Args:
            无。

        Returns:
            无。

        Raises:
            无（线程已死时 join 立即返回，天然幂等）。

        Side Effects:
            后台线程终止。

        Example:
            无（见 MCPClientManager.close）。
        """
        # call_soon_threadsafe：从非 loop 线程安全地请求停止（直接调 stop 会竞态）
        self._loop.call_soon_threadsafe(self._loop.stop)
        # join 等线程收尾；daemon=True 保证即使卡死也不阻碍进程退出
        self._thread.join(timeout=_CLOSE_TIMEOUT_S)


class _MCPConnection:
    """一个 MCP server 的 stdio 客户端连接（子进程 + 会话上下文）。

    职责一句话：持有一条 server 子进程与其 ClientSession，向适配器暴露同步
    的 list_tools / call_tool。
    关键属性：_context stdio_client 的异步上下文管理器（持有子进程）；
    _session mcp.ClientSession（懒创建于 connect）；call_timeout_s 单次调用
    超时（来自 sandbox.command_timeout_seconds 配置）。
    生命周期：MCPClientManager.connect_all 创建并连接；close() 关闭；关闭
    后实例不可复用。
    并发与可变状态：会话非线程安全，假定工具单线程串行调用（与原生工具
    同一约定）；close 幂等（重复调用直接返回）。
    """

    def __init__(
        self,
        server_name: str,
        command: str,
        args: list[str],
        env: dict[str, str] | None,
        loop: _LoopThread,
        call_timeout_s: int,
        connect_timeout_s: int = _CONNECT_TIMEOUT_S,
    ) -> None:
        """固化连接配置（不启动任何东西）。

        一段话总述：构造只记参数；真正的子进程与握手发生在 connect()——
        拆开构造与连接让「配置校验失败」无需清理半开的进程。

        Args:
            server_name: server 名（配置键，兼作工具命名空间源）。
            command: server 启动命令（stdio 传输）。
            args: 启动命令参数列表。
            env: 传给子进程的环境变量映射；None 表示不注入额外变量。
            loop: 共享的后台事件循环线程（全部 server 共用一条）。
            call_timeout_s: 单次 list_tools / call_tool 硬超时（秒）。
            connect_timeout_s: 握手超时（默认 30s，见 _CONNECT_TIMEOUT_S 注释）。

        Returns:
            无（构造器）。

        Raises:
            无。

        Side Effects:
            仅固化实例属性。

        Example:
            无（见 MCPClientManager._make_connection）。
        """
        self.server_name = server_name
        self._command = command
        self._args = args
        self._env = env
        self._loop = loop
        self._call_timeout_s = call_timeout_s
        self._connect_timeout_s = connect_timeout_s
        self._context: Any = None
        self._session: Any = None

    def connect(self) -> None:
        """启动 server 子进程并完成 MCP initialize 握手。

        一段话总述：把 stdio_client 与 ClientSession 两个异步上下文手工
        打开并挂在实例上（生命周期由本对象持有到 close 为止——不能用
        async with，因为会话要跨多次同步调用存活）。

        Args:
            无。

        Returns:
            无。

        Raises:
            TimeoutError: 握手超时；其余异常原样透传（进程启动失败等）——
            由 MCPClientManager.connect_all 统一降级为「跳过该 server」。

        Side Effects:
            起一个 server 子进程并与之完成协议握手。

        Example:
            无（见 connect_all）。
        """
        # 延迟导入（见模块 docstring 硬约束）：mcp 符号只在函数体内出现
        from mcp import ClientSession, StdioServerParameters, stdio_client

        async def _open() -> tuple[Any, Any]:
            """打开 stdio 上下文与 ClientSession 并完成 initialize 握手。

            Args:
                无参数（server 启动参数经闭包 self._command/_args/_env 传入）。

            Returns:
                (context, session) 二元组：stdio 异步上下文（持有 server
                子进程）与完成握手的 ClientSession，由 _MCPConnection 持有
                到 close()。
            """
            # 手工管理异步上下文：会话生命周期由 _MCPConnection 持有到 close()
            params = StdioServerParameters(command=self._command, args=self._args, env=self._env)
            context = stdio_client(params)
            streams = await context.__aenter__()
            session = ClientSession(*streams)
            await session.__aenter__()
            # initialize 握手：MCP 协议要求任何工具请求前先完成能力协商
            await session.initialize()
            return context, session

        # 握手带硬超时：防坏 server 挂死 build 流程（见 _CONNECT_TIMEOUT_S 注释）
        self._context, self._session = self._loop.run_coro(_open(), self._connect_timeout_s)

    def list_tools(self) -> list[dict[str, Any]]:
        """列出远端工具，返回 [{name, description, input_schema}]。

        一段话总述：register_into 的数据来源——把 MCP 协议的 Tool 对象
        规整成适配器需要的三个字段。

        Args:
            无。

        Returns:
            工具描述列表；inputSchema 缺失时给空 object 兜底（OpenAI schema
            要求 parameters 字段必须存在）。

        Raises:
            TimeoutError: 调用超时；其余异常透传——由 register_into 统一
            降级为「跳过该 server」。

        Side Effects:
            与远端 server 的一次 list_tools 往返。

        Example:
            无（见 register_into）。
        """
        # 协程投递到共享后台 loop 执行（桥接机制见 _LoopThread.run_coro）
        result = self._loop.run_coro(self._session.list_tools(), self._call_timeout_s)
        tools: list[dict[str, Any]] = []
        for tool in result.tools:
            # inputSchema 兜底：见 Returns 说明的 parameters 字段约束
            raw_schema = getattr(tool, "inputSchema", None)
            schema = dict(raw_schema) if isinstance(raw_schema, dict) else {
                "type": "object",
                "properties": {},
            }
            tools.append(
                {"name": tool.name, "description": tool.description or "", "input_schema": schema}
            )
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """同步调用远端工具并聚合文本结果。

        一段话总述：MCPToolAdapter.run 的执行核心——call_tool 往返 + isError
        检查 + 文本块聚合。

        Args:
            name: 远端工具名（不带命名空间前缀）。
            arguments: 工具参数字典（LLM 生成，原样透传）。

        Returns:
            聚合后的纯文本结果（多个 text 内容块以换行连接）。

        Raises:
            RuntimeError: 远端返回 isError=True（工具逻辑失败而非传输失败——
            必须显式抛出让适配器转错误观察，不能当成功返回空串）；
            TimeoutError: 调用超时。

        Side Effects:
            远端工具的任意副作用（能力面不受本项目控制，这正是适配器
            requires_approval=True 的原因）。

        Example:
            无（见 MCPToolAdapter.run）。
        """
        async def _call() -> Any:
            """向远端 session 发起一次 call_tool 往返（带会话层读超时）。

            Args:
                无参数（工具名与参数经闭包 name/arguments 传入）。

            Returns:
                远端 CallToolResult 原始对象；isError 判定与文本聚合由
                外层 call_tool 收尾。
            """
            # read_timeout_seconds 是 MCP 会话层读超时；与外层 future.result
            # 的硬超时互为双保险（会话层先到则远端异常原样抛出）
            return await self._session.call_tool(
                name,
                arguments=arguments,
                read_timeout_seconds=timedelta(seconds=self._call_timeout_s),
            )

        # 外层留 5s 余量：让会话层的错误（isError/超时异常）优先于外层
        # TimeoutError 浮出，错误信息更有诊断价值
        result = self._loop.run_coro(_call(), self._call_timeout_s + 5)
        # isError 是 MCP 协议的远端错误位：True 时内容区可能有错误文本，
        # 但整体必须按失败处理
        if bool(getattr(result, "isError", False)):
            raise RuntimeError(self._extract_text(result) or "远端工具返回错误")
        return self._extract_text(result)

    def _extract_text(self, result: Any) -> str:
        """从 CallToolResult.content 聚合纯文本块。

        一段话总述：MCP 内容块是多态的（text/image/audio/resource...），
        观察流只承载文本——非文本块整体丢弃并在缺失时返回空串。

        Args:
            result: call_tool 的返回对象（鸭子属性访问 content）。

        Returns:
            全部 text 块以换行连接的字符串；无文本块时为空串。

        Raises:
            无。

        Side Effects:
            无。

        Example:
            无（见 call_tool 的调用处）。
        """
        parts: list[str] = []
        # getattr 兜底：异常返回对象可能缺 content 字段
        for item in getattr(result, "content", []) or []:
            # 只聚合 text 块：观察流是纯文本世界（见一段话总述）
            text = getattr(item, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return "\n".join(parts)

    def close(self) -> None:
        """关闭会话与子进程上下文；幂等。

        一段话总述：先关 ClientSession 再关 stdio 上下文（后者负责终止
        server 子进程）——顺序不可反，会话可能还有在途请求。

        Args:
            无。

        Returns:
            无。

        Raises:
            无（关闭失败只能吞——见 except 分支说明）。

        Side Effects:
            终止 server 子进程与 stdio 管道。

        Example:
            无（见 MCPClientManager.close）。
        """
        # 幂等入口：未连接或已关闭直接返回
        if self._session is None:
            return
        # 先取引用再置空：即使关闭流程挂死，实例也不再对外提供已死的会话
        session, context = self._session, self._context
        self._session = None
        self._context = None

        async def _close() -> None:
            """按「先会话后进程上下文」顺序关闭连接资源。

            Args:
                无参数（session/context 经闭包捕获，外层已先取引用再置空）。

            Returns:
                无（仅执行两个 __aexit__ 收尾，不产出返回值）。
            """
            # 顺序：先会话后进程上下文（见一段话总述的理由）
            await session.__aexit__(None, None, None)
            await context.__aexit__(None, None, None)

        try:
            self._loop.run_coro(_close(), _CLOSE_TIMEOUT_S)
        except Exception:
            # 关闭失败只能吞：子进程随主进程退出回收，绝不能让收尾炸掉主
            # 流程（MCP 是可选能力，规格 §8.2 要求它不影响主流程）
            pass


class MCPToolAdapter(Tool):
    """把单个 MCP server 工具包装成原生 Tool 体系的一员。

    职责一句话：让外部 MCP 工具以与原生工具完全相同的形态（schema/审批/
    执行/截断）进入注册表，Guard 与审批管线无需任何特判。
    关键属性：name=远端工具原名（注册键由 register_into 加 server 命名空间
    前缀）；requires_approval=True（外部能力面不可控，一律按危险工具审批，
    保守优先）；input_schema 来自远端声明的 inputSchema。
    生命周期：register_into 创建并注册，随 Run 存活；持有一条共享会话引用
    （连接由 MCPClientManager 统一关闭）。
    并发与可变状态：无内部状态；底层会话假定单线程串行调用。
    """

    # 保守审批标记：MCP 工具可能读写宿主文件系统，宁可多一次人工确认
    requires_approval = True

    def __init__(
        self,
        server_name: str,
        tool_name: str,
        description: str,
        input_schema: dict[str, Any],
        client: _MCPConnection,
        settings: Settings,
    ) -> None:
        """固化工具元数据与底层会话。

        一段话总述：register_into 为每个远端工具建一个适配器实例；name/
        description/input_schema 三个契约属性在实例上落位。

        Args:
            server_name: 所属 server 名（注册时的命名空间源，也进 meta 供追溯）。
            tool_name: 远端工具名（注册键 = f"{server_name}.{tool_name}"）。
            description: 远端声明的用途描述；为空时给合成描述（OpenAI
                schema 的 description 字段不能是空串，否则模型无从选择）。
            input_schema: 远端声明的参数 schema（JSON Schema object）。
            client: 所属 server 的连接（duck 之下的 ClientSession 桥）。
            settings: 全量配置（消费 agent.max_output_chars 截断）。

        Returns:
            无（构造器）。

        Raises:
            无。

        Side Effects:
            仅固化实例属性。

        Example:
            无（见 register_into 的装配循环）。
        """
        self.server_name = server_name
        self.tool_name = tool_name
        # Tool 契约属性在实例上落位：注册表读的是实例属性而非类注解
        self.name = tool_name
        self.description = description or f"MCP 工具 {server_name}.{tool_name}"
        self.input_schema = (
            input_schema if isinstance(input_schema, dict) else {"type": "object", "properties": {}}
        )
        self._client = client
        self._settings = settings

    def run(self, **kwargs: Any) -> ToolResult:
        """经共享会话调用远端工具并截断输出。

        一段话总述：ToolRegistry.execute 调入（Guard 判 NEED_APPROVAL、审批
        通过后才到达）；调用失败统一转错误观察，绝不炸 Run。

        Args:
            **kwargs: LLM 按 input_schema 生成的参数原样透传远端。

        Returns:
            ok=True：output 为远端文本结果（已按 agent.max_output_chars
            截断——远端输出规模完全不可控）；meta 含 server 与 tool 供追溯。
            ok=False：调用超时 / 远端 isError / 断连，error 带工具全名。

        Raises:
            无（一切异常转 ok=False；这是 Tool 契约的统一要求）。

        Side Effects:
            远端工具的任意副作用（不可控，故 requires_approval=True）。

        Example:
            无（依赖真实 MCP server，见 tests/ 的 mock 用例）。
        """
        try:
            # 参数原样透传：适配器不理解远端语义，校验是远端的责任
            text = self._client.call_tool(self.tool_name, dict(kwargs))
        except Exception as exc:
            # MCP 的一切失败（断连/超时/远端 isError）都转错误观察（见模块
            # docstring「异常即观察」的同一降级哲学）
            return ToolResult(
                ok=False,
                error=f"MCP 调用失败（{self.server_name}.{self.tool_name}）: {exc}",
            )
        return ToolResult(
            ok=True,
            # 同一截断策略：远端输出与本地工具输出一视同仁（规格 §8.2）
            output=truncate_output(text, self._settings.agent.max_output_chars),
            meta={"server": self.server_name, "tool": self.tool_name},
        )


class MCPClientManager:
    """MCP 客户端集合管理器：connect_all → register_into → close 三段式。

    职责一句话：可选 MCP 能力的总开关与装配线——enabled=false 或 mcp 未装
    时全部方法安全空转，主流程零感知。
    关键属性：_settings 全量配置（读 mcp.enabled / mcp.servers /
    sandbox.command_timeout_seconds）；_loop 共享后台事件循环线程（惰性
    创建）；_connections server 名 → 连接。
    生命周期：AgentRunner.create 在 mcp.enabled=true 时创建；Run 收尾必须
    调 close() 释放子进程；关闭后实例不可复用。
    并发与可变状态：装配阶段（connect_all/register_into）假定单线程执行；
    _connections 字典装配完成后即冻结只读。
    """

    def __init__(self, settings: Settings) -> None:
        """固化配置；不创建任何连接。

        一段话总述：构造零副作用——连事件循环线程都不起（见 _LoopThread
        docstring 的惰性策略），保证未启用 MCP 的进程完全不付任何代价。

        Args:
            settings: 全量配置。

        Returns:
            无（构造器）。

        Raises:
            无。

        Side Effects:
            仅固化实例属性。

        Example:
            无（见 AgentRunner.create 的装配）。
        """
        self._settings = settings
        self._loop: _LoopThread | None = None
        self._connections: dict[str, _MCPConnection] = {}

    def connect_all(self, servers: dict[str, Any] | None = None) -> int:
        """按配置连接全部 MCP server，返回成功连接数。

        一段话总述：三段式的第一段；enabled=false / 无 server 配置 /
        mcp 未安装三种情况都静默返回 0——「不影响主流程」是硬约束（规格
        §8.2），一条 stderr 警告是唯一的痕迹。

        Args:
            servers: server 配置映射（{名字: {command, args?, env?}}）；
            None 时读 settings.mcp.servers。

        Returns:
            成功连接的 server 数（0 即「无 MCP 可用」，调用方应继续主流程）。

        Raises:
            无（单 server 失败只跳过；见循环内的 try/except 说明）。

        Side Effects:
            可能启动后台事件循环线程与若干 server 子进程；可能向 stderr
            写警告行。

        Example:
            无（见 AgentRunner.create）。
        """
        # 总开关：enabled=false（默认）时 MCP 整体关闭，主流程零感知
        if not self._settings.mcp.enabled:
            return 0
        # 配置来源：显式参数优先，缺省读 settings
        configs = servers if servers is not None else dict(self._settings.mcp.servers)
        # 无 server 配置：开启开关但没配服务器，同样静默空转
        if not configs:
            return 0
        # mcp 未安装：降级为 stderr 警告（规格 §8.2：缺失不影响主流程）
        if not _mcp_available():
            print(
                "[codefix] 警告: mcp 包未安装，跳过 MCP 工具接入"
                "（可选安装: pip install 'codefix-agent[mcp]'）",
                file=sys.stderr,
            )
            return 0
        # 惰性启动共享事件循环线程：只有确实有 server 要连才创建（见 __init__ 策略）
        self._loop = _LoopThread()
        self._loop.start()
        for name, cfg in configs.items():
            # 单 server 失败只跳过：一台坏 server（命令不存在/握手超时）不能
            # 拖垮整个 build 流程——这正是三段式把连接与注册分开的意义
            try:
                conn = self._make_connection(name, cfg)
                conn.connect()
                self._connections[name] = conn
            except Exception as exc:
                print(
                    f"[codefix] 警告: MCP server {name} 连接失败，已跳过: {exc}",
                    file=sys.stderr,
                )
        # 全军覆没：关掉刚起的循环线程，不留空转资源
        if not self._connections:
            self.close()
        return len(self._connections)

    def _make_connection(self, name: str, cfg: Any) -> _MCPConnection:
        """从单条 server 配置构造连接对象（只构造不连接）。

        一段话总述：配置形态校验的唯一入口——坏配置抛 ValueError，由
        connect_all 的循环统一降级为「跳过该 server」。

        Args:
            name: server 名（配置键）。
            cfg: 配置值，期望 {command: str, args: list, env: dict}。

        Returns:
            未连接的 _MCPConnection。

        Raises:
            ValueError: cfg 不是映射或缺字符串 command 字段。

        Side Effects:
            无。

        Example:
            无（见 connect_all 的调用处）。
        """
        # 形态校验：command 是 stdio 传输的必需字段，缺失即配置错误
        if not isinstance(cfg, dict) or not isinstance(cfg.get("command"), str):
            raise ValueError(f"MCP server {name} 配置需含字符串字段 command")
        return _MCPConnection(
            server_name=name,
            command=cfg["command"],
            # args 统一转字符串：yaml 里可能写成其它标量类型
            args=[str(a) for a in cfg.get("args", [])],
            # env 空映射归一为 None：StdioServerParameters 的惯例是不传即继承
            env=cfg.get("env") or None,
            loop=self._loop,
            call_timeout_s=self._settings.sandbox.command_timeout_seconds,
        )

    def register_into(self, registry: ToolRegistry) -> int:
        """把已连接 server 的全部工具适配注册进注册表，返回注册数。

        一段话总述：三段式的第二段；命名空间 = server 名，注册键为
        f"{server}.{tool}"（规格 §8.2 的冲突解决约定）。

        Args:
            registry: 主注册表（build_registry 的产物）。

        Returns:
            注册成功的工具数（0 即无外部工具，主流程照常运转）。

        Raises:
            无（register 的重名冲突会以 ValueError 冒出——此时主注册表已
            含同名 server，属装配方错误，让其暴露）。

        Side Effects:
            向 registry 追加若干 MCPToolAdapter（此后它们成为 Agent 可见
            工具，执行统一走 ToolRegistry.execute → Guard + 审批 + 截断）。

        Example:
            无（见 AgentRunner.create 的装配）。
        """
        count = 0
        for server_name, conn in self._connections.items():
            try:
                tools = conn.list_tools()
            except Exception as exc:
                # list_tools 失败（server 不支持/断连/超时）只跳过该 server：
                # 与 connect_all 的降级哲学一致——可选能力不拖垮主流程
                print(
                    f"[codefix] 警告: MCP server {server_name} 列工具失败，已跳过: {exc}",
                    file=sys.stderr,
                )
                continue
            for tool in tools:
                # namespace 隔离：注册键 f"{server}.{tool}"，防与原生工具重名
                registry.register(
                    MCPToolAdapter(
                        server_name,
                        tool["name"],
                        tool["description"],
                        tool["input_schema"],
                        conn,
                        self._settings,
                    ),
                    namespace=server_name,
                )
                count += 1
        return count

    def close(self) -> None:
        """关闭全部连接与后台循环（幂等）。

        一段话总述：三段式的收尾；Run 结束时必须调用，否则 server 子进程
        悬挂到主进程退出（daemon 兜底但资源不干净）。

        Args:
            无。

        Returns:
            无。

        Raises:
            无（各层 close 自身幂等且吞异常）。

        Side Effects:
            终止全部 server 子进程与后台事件循环线程。

        Example:
            无（见 AgentRunner 的收尾路径）。
        """
        # 逐连接关闭：_MCPConnection.close 自身幂等且吞异常
        for conn in self._connections.values():
            conn.close()
        self._connections.clear()
        # 循环线程只在确实起过时才关（connect_all 的惰性策略对应回收）
        if self._loop is not None:
            self._loop.close()
            self._loop = None


__all__ = ["MCPClientManager", "MCPToolAdapter"]
