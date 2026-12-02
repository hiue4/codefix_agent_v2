"""AgentRunner：依赖组装、图驱动、interrupt 审批恢复与结算落库（规格 §8.6）。

架构位置：本模块位于编排层顶层，上游是 cli/main.py 与 dashboard/eval（它们只
调用 run/arun + 读写 RunStore）；下游是本包 graph/nodes/guard/planner/
reflector 与 llm/tools/context/store/sandbox/hitl 各基础设施模块。

依赖边界：允许依赖 core/* 与各基础设施包的公开接口；禁止内联业务逻辑——
本类只做「组装 → 驱动 → 落库」，不实现任何节点语义（规格 §8.6 职责边界）。

关键概念：
    - 「按任务重建依赖」：registry / sandbox / guard / ContextManager 绑定
      具体仓库路径，因此每次 run() 都从 Task 重建一套（_prepare_for_task）；
      LLM 与两个 Store 是进程级单例，跨任务复用。
    - 「interrupt → resume 循环」：approval 节点 interrupt() 挂起后，
      graph.stream() 吐出 __interrupt__ 块；本类把它交给 ApprovalGate 决策，
      再以 Command(resume=approved) 从同一线程档案（thread_id=run_id）
      继续流式执行，直到图自然终止。子图内 interrupt 同样走这条路。
    - 「Run 级兜底」：任何未捕获异常都转成 FAILED 的 RunResult
      （final_output 带 [运行异常] 前缀，规格 §14），已有轨迹与补丁保留。
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from langgraph.types import Command

from codefix.core.graph import compile_graph
from codefix.core.guard import Guard
from codefix.core.nodes import GraphDeps, estimate_cost
from codefix.core.planner import Planner
from codefix.core.reflector import Reflector
from codefix.core.settings import Settings
from codefix.core.state import initial_state
from codefix.core.types import ApprovalRequest, RunResult, Task, Usage
from codefix.hitl.approval import LangGraphApprovalAdapter
from codefix.llm.llm_factory import LLMFactory
from codefix.store import RunStore, TraceStore, build_checkpointer

if TYPE_CHECKING:
    from codefix.hitl.approval import ApprovalGate
    from codefix.llm.base_llm import BaseLLM

    OnUpdate = Callable[[str, dict], None]


class AgentRunner:
    """一次任务的驱动器：组装依赖 → 驱动图 → 提取结算。

    关键属性：
        settings: 全量配置引用。
        store / trace: SQLite 落库与 JSONL 事件流（进程级，跨 Run 复用）。
        approval: 审批门（manual=CLIPromptGate / auto=AutoApproveGate）。
        approval_adapter: interrupt 载荷与 resume 值的协议桥。
        llm: LLM 客户端（进程级）。
        checkpointer: LangGraph 状态持久化器（sqlite/memory/None）。
        _mcp_manager: MCP 客户端管理器（可空；register_into 注入工具）。

    生命周期：由 create() 构造；可连续 run 多个 Task（依赖按任务重建）。
    非线程安全：stream 循环持有图与线程档案状态，单线程串行为设计前提。
    """

    def __init__(
        self,
        settings: Settings,
        graph: Any,
        store: RunStore,
        approval: ApprovalGate,
        guard: Guard | None = None,
        *,
        deps: GraphDeps | None = None,
        checkpointer: Any = None,
        llm: BaseLLM | None = None,
        trace: TraceStore | None = None,
        mcp_manager: Any = None,
    ) -> None:
        """注入进程级组件（规格 §8.6 签名 + 内部必需项）。

        Args:
            settings: 全量配置。
            graph: 已编译图（通常 None——run() 按任务重建后编译）。
            store: RunStore 实例。
            approval: 审批门。
            guard: 预构建 Guard（可选；run() 按任务重建）。
            deps: 预构建依赖（可选；测试注入用）。
            checkpointer: 持久化器（None 表示配置为 none 或尚未装配）。
            llm: LLM 客户端（None 时 run() 用 self._llm）。
            trace: TraceStore（None 时按 settings.traces_dir() 自建）。
            mcp_manager: MCP 管理器（可空；enabled=false 时完全不介入）。

        Returns:
            无（构造器；LLM 配置错误在 create 阶段暴露为 ConfigError）。
        """
        self.settings = settings
        self.graph = graph
        self.store = store
        self.approval = approval
        self.guard = guard
        self.deps = deps
        self.checkpointer = checkpointer
        self._llm = llm
        self.trace = trace or TraceStore(settings.traces_dir())
        self.approval_adapter = LangGraphApprovalAdapter()
        self._mcp_manager = mcp_manager

    # ── 工厂 ────────────────────────────────────────────────────────────────

    @classmethod
    def create(
        cls,
        settings: Settings,
        *,
        mode: str | None = None,
        approval_gate: ApprovalGate | None = None,
        llm: BaseLLM | None = None,
        mcp_manager: Any = None,
    ) -> AgentRunner:
        """组装进程级组件并返回 Runner（规格 §8.6 工厂签名）。

        Args:
            settings: 全量配置。
            mode: 模式覆盖（None 用 settings.agent.mode）。
            approval_gate: 审批门覆盖（None 时按 settings.agent.approval：
                manual → CLIPromptGate，auto → AutoApproveGate）。
            llm: LLM 覆盖（None 时 LLMFactory.create；测试传 FakeLLM）。
            mcp_manager: MCP 管理器（可空）。

        Returns:
            就绪的 AgentRunner；具体仓库相关组件在 run() 时按任务重建。

        Raises:
            ConfigError: LLM 配置非法（provider 未知 / 缺密钥）——CLI 映射
                退出码 2。
        """
        from codefix.hitl.approval import AutoApproveGate, CLIPromptGate

        if mode:
            settings.agent.mode = mode
        resolved_llm = llm if llm is not None else LLMFactory.create(settings)
        store = RunStore(settings.db_path())
        checkpointer = build_checkpointer(
            settings.graph.checkpointer, settings.db_path()
        )
        if approval_gate is not None:
            gate = approval_gate
        else:
            # 审批门按配置二选一：auto 全自动放行；manual 终端问询
            gate = CLIPromptGate() if settings.agent.approval == "manual" else AutoApproveGate()
        return cls(
            settings,
            None,
            store,
            gate,
            checkpointer=checkpointer,
            llm=resolved_llm,
            mcp_manager=mcp_manager,
        )

    # ── 按任务重建依赖 ──────────────────────────────────────────────────────

    def _prepare_for_task(self, task: Task) -> GraphDeps:
        """按 Task 重建 registry/sandbox/guard/context 等仓库绑定依赖。

        Args:
            task: 待修复任务（repo_path 决定沙箱与 Guard 边界）。

        Returns:
            组装完毕的 GraphDeps；MCP 工具（若有）也已注册进 registry。

        Side Effects:
            创建沙箱实例与工具注册表；不落库不执行任何命令。
        """
        # 沙箱与注册表绑定具体仓库：每次任务重建（规格 §8.6 职责边界）
        from codefix.context.manager import ContextManager
        from codefix.sandbox import create_sandbox
        from codefix.tools import build_registry

        sandbox = create_sandbox(self.settings.sandbox, task.repo_path)
        registry = build_registry(
            repo_root=task.repo_path,
            sandbox=sandbox,
            settings=self.settings,
            test_command=task.test_command,
        )
        # MCP 工具经同一注册表注入：走同一套 Guard+审批+截断约束
        if self._mcp_manager is not None:
            self._mcp_manager.register_into(registry)
        guard = Guard(self.settings, task.repo_path, registry)

        def test_runner(command: str) -> str:
            """ContextManager 的失败测试执行器：统一经注册表走沙箱。

            Args:
                command: 测试命令（通常就是 task.test_command）。

            Returns:
                输出文本（失败时也要把 stdout/stderr 带回去供 traceback 解析）。
            """
            result = registry.execute("run_tests", {"command": command})
            return result.output if result.output else result.error

        context_manager = ContextManager(self.settings, test_runner)
        planner = Planner(self._llm, self.settings)
        reflector = Reflector(self._llm, self.settings)
        mode = self.settings.agent.mode
        # 预算公平性：multiagent 三角色协作天然步数多，用 agents 节的
        # 专属预算（默认 40）覆盖单一 Agent 的 max_steps——实测单 20 步
        # 对 multiagent 结构性不公平（一轮评估 14 失败中 8 条步数触顶）
        if mode == "multiagent" and self.settings.agents.multiagent_max_steps:
            self.settings.agent.max_steps = self.settings.agents.multiagent_max_steps
        return GraphDeps(
            settings=self.settings,
            llm=self._llm,
            registry=registry,
            guard=guard,
            store=self.store,
            trace=self.trace,
            planner=planner,
            reflector=reflector,
            context_manager=context_manager,
            approval_gate=self.approval,
            approval_adapter=self.approval_adapter,
            mode=mode,
            has_checkpointer=self.checkpointer is not None,
        )

    def _build_task_graph(self, deps: GraphDeps) -> Any:
        """按模式编译本次任务的可执行图。

        Args:
            deps: 任务级依赖。

        Returns:
            CompiledStateGraph；multiagent 模式换用 build_multi_graph
            （延迟 import 防止单 Agent 模式无谓加载 agents 包）。
        """
        if deps.mode == "multiagent":
            # multiagent：子图必须挂同一 Checkpointer（子图内 interrupt 挂起
            # 恢复的前提，§8.9），因此顶图与三个角色子图在这里统一编译
            from codefix.core.agents import build_multi_graph

            top = build_multi_graph(deps, checkpointer=self.checkpointer)
            return top.compile(checkpointer=self.checkpointer)
        return compile_graph(deps, checkpointer=self.checkpointer)

    # ── 同步驱动 ────────────────────────────────────────────────────────────

    def run(self, task: Task, *, on_update: OnUpdate | None = None) -> RunResult:
        """驱动一次完整 Run（规格 §8.6 签名）。

        Args:
            task: 待修复任务。
            on_update: 每个节点产出增量时的回调（node_name, update_dict），
                CLI 用它做实时分步展示。

        Returns:
            RunResult；任何 Run 级异常都收敛为 FAILED 结果（§14 兜底）。

        Side Effects:
            写 runs/steps/patches/approvals 表、事件流文件、真实执行仓库内
            命令与文件修改（经 Guard + 审批 + 沙箱约束）。
        """
        mode = self.settings.agent.mode
        try:
            return self._run_inner(task, mode, on_update)
        except Exception as exc:  # noqa: BLE001 - Run 级兜底（规格 §14）
            # 捕获一切（create_run 之前的装配错误等）：转 FAILED RunResult
            return self._failed_result(task, mode, exc)

    def _run_inner(
        self, task: Task, mode: str, on_update: OnUpdate | None
    ) -> RunResult:
        """run 的主流程体（create_run 之后的异常在这里收敛到同一 run_id）。

        Args:
            task: 待修复任务。
            mode: 运行模式。
            on_update: 节点增量回调（可空）。

        Returns:
            图自然终止后从状态提取的 RunResult；图递归耗尽或中途异常时
            返回同一 run_id 的 FAILED 结算（不留 RUNNING 孤儿行）。
        """
        from langgraph.errors import GraphRecursionError

        deps = self._prepare_for_task(task)
        run_id = self.store.create_run(task, mode)
        self.trace.emit(
            run_id,
            "run_start",
            {"mode": mode, "task": {"repo": task.repo_path, "test": task.test_command}},
        )
        graph = self._build_task_graph(deps)
        # 递归上限动态保底：规格默认 50 只够 react 约 8 轮工具步——真实
        # LLM 常需 list_dir/read/patch/test 多轮才能收敛。预算（max_steps/
        # token/墙钟）才是规格指定的仲裁者；递归上限必须宽于预算，
        # 否则预算未耗尽先撞 GraphRecursionError（实测教训）。
        recursion_limit = max(
            self.settings.graph.recursion_limit,
            self.settings.agent.max_steps * 20 + 200,
        )
        config = {
            "configurable": {"thread_id": run_id},
            "recursion_limit": recursion_limit,
        }
        state = initial_state(task, run_id=run_id, mode=mode)
        try:
            self._stream_with_approval(graph, state, config, on_update)
            return self._extract_result(graph, config, run_id)
        except GraphRecursionError:
            # 递归上限耗尽：优雅收尾（预算语义的近亲），而非异常兜底
            return self._aborted_result(
                graph, config, run_id,
                f"图递归上限耗尽（recursion_limit={recursion_limit}）——"
                "Agent 在预算内未能到达终点；可调大 graph.recursion_limit 或检查模型是否在空转",
            )
        except Exception as exc:  # noqa: BLE001 - Run 级兜底（规格 §14）
            # 中途异常：同一 run_id 结算 FAILED（此前实现会另建 run_id，
            # 在 runs 表留下永不结束的 RUNNING 孤儿行——实测缺陷，已修）
            return self._aborted_result(
                graph, config, run_id, f"[运行异常] {type(exc).__name__}: {exc}"
            )

    def _stream_with_approval(
        self,
        graph: Any,
        state: dict,
        config: dict,
        on_update: OnUpdate | None,
    ) -> None:
        """流式驱动图，遇 interrupt 交审批门后 resume，直到自然终止。

        Args:
            graph: 已编译图。
            state: 初始状态。
            config: LangGraph 运行配置（thread_id + recursion_limit）。
            on_update: 节点增量回调（可空）。

        Returns:
            无（结果经 _extract_result 从图终态提取）。

        Side Effects:
            审批交互（终端问询或 StoreGate 轮询）；每次 resume 重新进入流。
        """
        current_input: Any = state
        # interrupt 外循环：一次挂起对应一轮 resume；无挂起时首轮即完整执行
        while True:
            pending_interrupt: Any = None
            # updates 模式：每个超步产出 {节点名: 增量 dict}
            for chunk in graph.stream(current_input, config, stream_mode="updates"):
                # __interrupt__ 块：approval 节点挂起（含子图内挂起）
                if "__interrupt__" in chunk:
                    pending_interrupt = chunk["__interrupt__"][0]
                    break
                for node_name, update in chunk.items():
                    if on_update is not None:
                        on_update(node_name, update)
            if pending_interrupt is None:
                # 无挂起：图已自然终止（finalize → END）
                return
            # 交审批门决策（CLIPromptGate 终端问询 / StoreGate 轮询 / Auto 放行）
            approved = self._handle_interrupt(pending_interrupt)
            # Command(resume=...)：从挂起节点同一位置恢复，thread_id 不变
            current_input = Command(resume=approved)

    def _handle_interrupt(self, interrupt_obj: Any) -> bool:
        """把 interrupt 载荷还原成审批单并交审批门决策。

        Args:
            interrupt_obj: LangGraph Interrupt 对象（.value 是 build_interrupt_payload
                的产物：含 run_id/step_idx/tool/args）。

        Returns:
            是否批准（True=放行执行）。

        Side Effects:
            审批门内部可能阻塞等待人工（终端问询或轮询 approvals 表）。
        """
        payload = getattr(interrupt_obj, "value", None) or {}
        req = ApprovalRequest(
            run_id=str(payload.get("run_id", "")),
            step_idx=int(payload.get("step_idx", 0)),
            tool=str(payload.get("tool", "")),
            args=dict(payload.get("args", {})),
        )
        return bool(self.approval.request(req))

    def _extract_result(self, graph: Any, config: dict, run_id: str) -> RunResult:
        """从图终态提取 finalize 产出的 RunResult。

        Args:
            graph: 已执行完的图。
            config: 运行配置（get_state 按 thread_id 取快照）。
            run_id: Run id（兜底结果兜底用）。

        Returns:
            run_result 通道里的 RunResult；缺失时构造保守 FAILED 兜底。
        """
        snapshot = graph.get_state(config)
        values = getattr(snapshot, "values", {}) or {}
        result = values.get("run_result")
        if isinstance(result, RunResult):
            return result
        # 理论不可达（finalize 必产出 run_result）；防御性兜底防 None 外泄
        usage: Usage = values.get("usage", Usage())
        return RunResult(
            run_id=run_id,
            status=str(values.get("status", "FAILED") or "FAILED"),
            success=bool(values.get("last_test_ok", False)),
            steps=usage.steps,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=estimate_cost(
                usage.prompt_tokens, usage.completion_tokens, self.settings
            ),
            duration_ms=usage.elapsed_ms,
            final_output=str(values.get("final_output", "")),
            patches=list(values.get("patches", [])),
        )

    def _aborted_result(self, graph: Any, config: dict, run_id: str, message: str) -> RunResult:
        """把中途夭折的 Run 以同一 run_id 结算为 FAILED（不留 RUNNING 孤儿）。

        Args:
            graph: 已编译图（尽量从其终态提取用量与补丁）。
            config: 运行配置（get_state 按 thread_id 取快照）。
            run_id: 夭折的 Run id（结算复用它，绝不另建行）。
            message: 终态说明（递归耗尽或异常摘要，给人看）。

        Returns:
            status=FAILED 的 RunResult；图状态不可读时用量记 0（防御）。

        Side Effects:
            finish_run 落库 + run_end 事件——夭折的 Run 在列表里可见可回放。
        """
        values: dict = {}
        try:
            snapshot = graph.get_state(config)
            values = getattr(snapshot, "values", {}) or {}
        except Exception:  # noqa: BLE001 - 状态不可读时按零值结算，兜底不再抛
            pass
        usage: Usage = values.get("usage", Usage())
        result = RunResult(
            run_id=run_id,
            status="FAILED",
            success=False,
            steps=usage.steps,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=estimate_cost(
                usage.prompt_tokens, usage.completion_tokens, self.settings
            ),
            duration_ms=usage.elapsed_ms,
            final_output=message,
            patches=list(values.get("patches", [])),
            usage_by_agent={
                role: u.to_dict() for role, u in values.get("usage_by_agent", {}).items()
            },
        )
        self.store.finish_run(run_id, result)
        self.trace.emit(
            run_id,
            "run_end",
            {
                "status": "FAILED",
                "success": False,
                "steps": usage.steps,
                "tokens": usage.total_tokens,
                "cost_usd": result.cost_usd,
                "usage_by_agent": result.usage_by_agent,
            },
        )
        return result

    def _failed_result(self, task: Task, mode: str, exc: Exception) -> RunResult:
        """把 Run 级异常收敛为 FAILED 的 RunResult 并落库（规格 §14）。

        Args:
            task: 触发异常的任务。
            mode: 运行模式。
            exc: 未捕获异常。

        Returns:
            status=FAILED 的 RunResult，final_output 带 [运行异常] 前缀。

        Side Effects:
            创建 run 记录（若尚无）并 finish_run + run_end 事件——保证崩溃的
            Run 在列表里可见、轨迹可回放。
        """
        message = f"[运行异常] {type(exc).__name__}: {exc}"
        run_id = self.store.create_run(task, mode)
        result = RunResult(
            run_id=run_id,
            status="FAILED",
            success=False,
            steps=0,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            duration_ms=0,
            final_output=message,
        )
        self.store.finish_run(run_id, result)
        self.trace.emit(
            run_id, "run_end", {"status": "FAILED", "success": False, "steps": 0, "tokens": 0}
        )
        return result

    # ── 异步驱动 ────────────────────────────────────────────────────────────

    async def arun(self, task: Task) -> RunResult:
        """异步驱动一次 Run（规格 §8.6 签名）。

        Args:
            task: 待修复任务。

        Returns:
            与 run 相同语义的 RunResult。

        Side Effects:
            与 run 相同（唯一差异是流式驱动走 astream 协程）。
        """
        # 异步主体包在线程里跑同步流循环：节点实现全部同步（含阻塞审批门），
        # 直接 astream 会让同步 IO 卡住事件循环；线程隔离是务实解
        return await asyncio.to_thread(self.run, task)
