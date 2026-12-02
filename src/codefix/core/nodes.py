"""单 Agent 模式的全部图节点与路由函数（规格 §8.6 / §4.2 / §5.1）。

架构位置：本模块位于编排层（core/）的核心，上游是 core/graph.py（把节点函数
绑到 StateGraph）与 core/agents/subagent.py（复用 decide/guard/approval/
execute/record 的内层实现）；下游经 GraphDeps 调用 llm / tools / context /
store / hitl 各模块。被 runner.py 间接驱动。

依赖边界：允许依赖 core/types.py、core/state.py、core/settings.py、
core/parsing.py、core/guard.py、core/planner.py、core/reflector.py 与
各基础设施模块的**类型**（GraphDeps 注入实例，不在模块级 import 具体实现）；
禁止依赖 core/graph.py（防环：graph.py 反过来 import 本模块）与 cli/。

关键概念：
    - 「决策与执行分离」：decide 只让 LLM 选工具不执行；execute 才真正调
      ToolRegistry.execute。中间的 guard/approval 是安全闸门，让拒绝路径
      （DENY / 人工否决）永远有据可查。
    - 「GraphDeps 依赖注入」：所有外部依赖（LLM、注册表、Guard、存储…）
      收敛在一个类里由 AgentRunner.create 组装；节点工厂 make_*_node(deps)
      用闭包持有 deps，节点函数保持纯「state in → 增量 dict out」，便于
      单测直接构造调用。multiagent 子图用「换了角色工具注册表视图」的另一
      套 deps 复用同一批节点实现。
    - 「Step.state 语义」：steps 表每行的 state 字段 = 写入该行的节点名
      （§5.3）；record 写工具步（state="record"），diagnose/plan/reflect
      等节点各自写自己的里程碑步。
    - 「interrupt()」：LangGraph 的挂起原语，approval 节点抛出后图执行
      暂停并把控制权交还调用方，状态由 Checkpointer 持久化，之后用
      Command(resume=...) 从同一位置恢复。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from codefix.core.types import (
    ApprovalRequest,
    ChatResponse,
    ContextBundle,
    GuardAction,
    GuardDecision,
    Message,
    Plan,
    Reflection,
    RunResult,
    Step,
    Task,
    ToolCall,
    Usage,
)

if TYPE_CHECKING:  # 运行时零 import：仅类型注解，防编排层反向耦合实现模块
    from codefix.context.manager import ContextManager
    from codefix.core.planner import Planner
    from codefix.core.reflector import Reflector
    from codefix.core.settings import Settings
    from codefix.hitl.approval import ApprovalGate, LangGraphApprovalAdapter
    from codefix.llm.base_llm import BaseLLM
    from codefix.memory.compressor import ContextCompressor
    from codefix.store.run_store import RunStore
    from codefix.store.trace_store import TraceStore
    from codefix.tools.registry import ToolRegistry

# ── 节点名常量（规格 §8.6 强制命名） ──────────────────────────────────────────

NODE_DIAGNOSE = "diagnose"
NODE_PLAN = "plan"
NODE_DECIDE = "decide"
NODE_GUARD = "guard"
NODE_APPROVAL = "approval"
NODE_EXECUTE = "execute"
NODE_RECORD = "record"
NODE_REFLECT = "reflect"
NODE_FINALIZE = "finalize"
# ── multiagent 模式节点名（规格 §5.2） ──
NODE_SUPERVISOR = "supervisor"
NODE_REPORT = "report"
NODE_LOCATOR = "locator"
NODE_REPAIRER = "repairer"
NODE_CRITIC = "critic"

# 重复锁死硬闸阈值：同一「工具+参数」连续执行到第 4 次即拦截（前 3 次
# 给模型自我纠正的机会；实测 t007 中模型连读同一文件 16 遍烧光预算）
_REPEAT_DENY_THRESHOLD = 3

# 估算单价的内置兜底值已并入 estimate_cost 的默认分支（settings 缺省时
# 与 config/settings.yaml 的默认单价同源；历史美元口径 $0.27/$1.10 已随
# 「成本改人民币、单价可配置」一并废弃）。


class GraphDeps:
    """图运行的全部外部依赖——由 AgentRunner.create 组装注入。

    关键属性（逐个说明）：
        settings: 全量配置（预算/审批模式/截断长度都从这里读）。
        llm: 满足 BaseLLM 协议的客户端（真实或 FakeLLM）。
        registry: 工具注册表（角色子图会换成 build_role_registry 的视图）。
        guard: 安全守门人（预算→路径→测试文件→命令→审批五级校验）。
        store: RunStore（SQLite 落库）。
        trace: TraceStore（JSONL 事件流，回放源）。
        planner / reflector: 计划与反思（结构化输出 + 回退）。
        context_manager: 无 RAG 上下文构建器（内含先跑一次失败测试）。
        approval_gate: 审批门（无 Checkpointer 时同步问询；StoreGate 轮询）。
        approval_adapter: interrupt 载荷构造与 resume 值解析。
        mode: react | plan_execute | multiagent（决定 diagnose 后是否经 plan）。
        has_checkpointer: 图是否带 Checkpointer 编译（决定 approval 走
            interrupt 挂起还是同步问询）。
        compressor: 上下文压缩器（可空；token 紧张时由 decide 使用）。

    生命周期：每个 Run 由 AgentRunner.create 新建一套（registry/guard 绑定
    具体 repo_root）；Run 结束后随 Runner 释放，不跨 Run 复用。multiagent
    子图共享同一 store/trace/llm，但各自持有角色化的 registry 视图。
    """

    def __init__(
        self,
        *,
        settings: Settings,
        llm: BaseLLM,
        registry: ToolRegistry,
        guard: Any,
        store: RunStore,
        trace: TraceStore,
        planner: Planner,
        reflector: Reflector,
        context_manager: ContextManager,
        approval_gate: ApprovalGate,
        approval_adapter: LangGraphApprovalAdapter,
        mode: str,
        has_checkpointer: bool,
        compressor: ContextCompressor | None = None,
    ) -> None:
        """按关键字参数全量注入（防位置参数错位）。

        Args:
            见 GraphDeps 类 docstring 的逐字段说明。

        Returns:
            无（构造器）。
        """
        self.settings = settings
        self.llm = llm
        self.registry = registry
        self.guard = guard
        self.store = store
        self.trace = trace
        self.planner = planner
        self.reflector = reflector
        self.context_manager = context_manager
        self.approval_gate = approval_gate
        self.approval_adapter = approval_adapter
        self.mode = mode
        self.has_checkpointer = has_checkpointer
        self.compressor = compressor

    def clone_with_registry(self, registry: ToolRegistry) -> GraphDeps:
        """换工具注册表视图复制一份 deps（multiagent 子图工厂用）。

        Args:
            registry: 角色化的注册表视图（build_role_registry 产物）。

        Returns:
            除 registry 外全部字段同源的浅拷贝——store/trace/llm 共享同一
            实例，保证子图用量与事件落进同一 Run。
        """
        clone = GraphDeps(
            settings=self.settings,
            llm=self.llm,
            registry=registry,
            guard=self.guard,
            store=self.store,
            trace=self.trace,
            planner=self.planner,
            reflector=self.reflector,
            context_manager=self.context_manager,
            approval_gate=self.approval_gate,
            approval_adapter=self.approval_adapter,
            mode=self.mode,
            has_checkpointer=self.has_checkpointer,
            compressor=self.compressor,
        )
        return clone


# ── 通用助手 ──────────────────────────────────────────────────────────────────


def now_ms() -> int:
    """当前单调毫秒数（节点耗时统计用；测试也可 monkeypatch time）。

    Args:
        无（纯时钟读取）。

    Returns:
        time.monotonic() 换算的毫秒 int；单调时钟不受系统时间回拨影响。
    """
    return int(time.monotonic() * 1000)


def estimate_cost(prompt_tokens: int, completion_tokens: int, settings: Any = None) -> float:
    """按配置单价估算成本（规格：仅相对比较，非账单）。

    Args:
        prompt_tokens: 提示词 token 总量。
        completion_tokens: 补全 token 总量。
        settings: 全量配置（读 llm.price_input_per_m /
            price_output_per_m，人民币默认 ¥2/¥8 每百万——DeepSeek 官网
            定价口径，可配置覆盖）；None 时用内置默认同款单价。

    Returns:
        估算成本（币种由 settings.llm.currency 决定，默认 CNY），
        保留 6 位小数。真实账单以平台后台为准。
    """
    if settings is not None:
        price_in = float(settings.llm.price_input_per_m)
        price_out = float(settings.llm.price_output_per_m)
    else:
        # 无配置场景（测试桩）用与默认配置一致的单价
        price_in, price_out = 2.0, 8.0
    return round(
        prompt_tokens / 1_000_000 * price_in
        + completion_tokens / 1_000_000 * price_out,
        6,
    )


def persist_step(deps: GraphDeps, state: dict, step: Step, *, agent: str = "") -> None:
    """把一步轨迹写入 steps 表并发出对应 tool_result 事件（规格 §8.11/§13）。

    Args:
        deps: 图依赖（store/trace 在此落库）。
        state: 当前图状态（读 run_id）。
        step: 待持久化的轨迹步。
        agent: 角色归属（multiagent 模式传角色名；单 Agent 为空）。

    Side Effects:
        写 SQLite steps 表一行 + JSONL 事件流一条 tool_result 事件。
        这两处是「steps 表 = 人读摘要行 / .events.jsonl = 回放源」双写约定
        （规格 §8.11），任何一方的缺失都会破坏 replay 一致性（AC17）。

    Returns:
        无（纯落库；异常由 sqlite 层上抛转 Run 级兜底）。
    """
    run_id = state.get("run_id", "")
    deps.store.append_step(run_id, step)
    deps.trace.emit(
        run_id,
        "tool_result",
        {
            "idx": step.idx,
            "state": step.state,
            "tool": step.tool,
            "args": step.args,
            "ok": step.ok,
            "observation": step.observation,
            "elapsed_ms": step.elapsed_ms,
            "tokens": step.tokens,
        },
        agent=agent,
    )


def make_node_wrapper(
    name: str, deps: GraphDeps, fn: Callable[[dict], dict]
) -> Callable[[dict], dict]:
    """包一个节点函数：统一发 node_enter/node_exit 事件并计时（§13.1）。

    Args:
        name: 节点名（与 StateGraph 绑定名一致，进事件流）。
        deps: 闭包持有的图依赖（事件发射用）。
        fn: 裸节点函数（state → 增量 dict）。

    Returns:
        包装后的节点函数；包装层只做观测，不改任何返回值。
    """

    def wrapped(state: dict) -> dict:
        """节点包装体：进出场事件 + 计时，裸函数返回值原样透传。

        Args:
            state: LangGraph 传入的全局状态（含 run_id 与角色归属）。

        Returns:
            裸节点函数的返回增量（本包装不改任何返回值）。

        Side Effects:
            每次调用发 node_enter / node_exit 两个事件（§13.1 事件表）。
        """
        started = now_ms()
        # agent 归属：multiagent 子图由派活节点写进 state["role"]；单图为空
        agent = state.get("role", "")
        deps.trace.emit(state.get("run_id", ""), "node_enter", {"node": name}, agent=agent)
        result = fn(state)
        deps.trace.emit(
            state.get("run_id", ""),
            "node_exit",
            {"node": name, "elapsed_ms": now_ms() - started},
            agent=agent,
        )
        return result

    wrapped.__name__ = fn.__name__  # LangGraph 用函数名做节点展示
    return wrapped


def _emit_llm(deps: GraphDeps, state: dict, response: ChatResponse) -> None:
    """发出 llm_call 事件（每次 LLM 调用返回，规格 §13.1）。

    Args:
        deps: 图依赖（trace 发射器）。
        state: 当前状态（取 run_id 与角色归属）。
        response: 刚返回的 LLM 响应（取模型名、用量与工具请求名单）。

    Side Effects:
        向事件流追加一条 llm_call 事件（含模型请求的工具名单——排障
        「模型到底发了什么调用」的第一手证据）；不修改任何状态。

    Returns:
        无（纯事件发射）。

    Example:
        >>> _emit_llm(deps, state, response)  # doctest: +SKIP
    """
    deps.trace.emit(
        state.get("run_id", ""),
        "llm_call",
        {
            "model": response.model,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            # 工具请求名单：排障「模型发了什么」的第一手证据（实测教训：
            # 只靠最终执行序列无法区分「模型没发写调用」与「调用被吞」）
            "tool_calls": [c.name for c in response.tool_calls],
        },
        agent=state.get("role", ""),
    )


def _step(state: dict, node_name: str, **kwargs: Any) -> Step:
    """按当前 step_idx 构造下一步号的新 Step（工具步/里程碑步通用）。

    Args:
        state: 当前状态（读 step_idx）。
        node_name: 写入该步的图节点名（Step.state 语义，§5.3）。
        **kwargs: Step 其余字段（thought/tool/observation/ok 等）。

    Returns:
        idx = 当前 step_idx + 1 的新 Step；由调用方负责持久化。
    """
    return Step(idx=state.get("step_idx", -1) + 1, state=node_name, **kwargs)


def _safe_prompt_tokens(response: ChatResponse | None) -> int:
    """从可能为 None 的响应里安全取 prompt_tokens（回退路径无响应）。

    Args:
        response: LLM 响应；规则回退路径上可能为 None。

    Returns:
        prompt_tokens；response 为 None 时 0（记账不炸）。
    """
    return response.prompt_tokens if response is not None else 0


def _safe_completion_tokens(response: ChatResponse | None) -> int:
    """从可能为 None 的响应里安全取 completion_tokens。

    Args:
        response: LLM 响应；规则回退路径上可能为 None。

    Returns:
        completion_tokens；response 为 None 时 0。
    """
    return response.completion_tokens if response is not None else 0


# ── diagnose：初诊节点 ────────────────────────────────────────────────────────


def make_diagnose_node(deps: GraphDeps) -> Callable[[dict], dict]:
    """构造 diagnose 节点：先跑失败测试再干活（规格 §8.6 表第 1 行）。

    Args:
        deps: 图依赖（context_manager 内含失败测试执行器）。

    Returns:
        已包事件发射的节点函数（state → 增量 dict）。
    """

    def diagnose(state: dict) -> dict:
        """初诊：跑一次失败测试并构建无 RAG 上下文。

        Args:
            state: 全局状态（读 task/step_idx/run_id）。

        Returns:
            增量 dict：context（初诊上下文包）、usage（预算起表）、
            last_observation（react 模式第一轮 decide 的现场）、steps/step_idx
            （diagnose 里程碑步）。

        Side Effects:
            经 test_runner 真实执行一次失败测试；写 steps 表与事件流。
        """
        task: Task = state["task"]
        # build_context 内部经注入的 test_runner 跑一次失败测试（即「先拿
        # 失败现场再干活」），失败输出尾部保存在 bundle.notes 供提示词引用
        bundle: ContextBundle = deps.context_manager.build_context(task, task.repo_path)
        # 初诊观察：让 react 模式（无 plan 节点）的 decide 第一轮就能看到现场
        observation = "初诊完成。失败测试输出尾部：\n" + bundle.notes
        step = _step(
            state,
            NODE_DIAGNOSE,
            observation=observation,
            thought="先跑一次失败测试并构建无 RAG 上下文",
        )
        persist_step(deps, state, step)
        return {
            "context": bundle,
            "usage": Usage(),  # 预算计时从这里起表（§8.6：初始化预算计时）
            "last_observation": observation,
            "steps": [step],
            "step_idx": step.idx,
        }

    return make_node_wrapper(NODE_DIAGNOSE, deps, diagnose)


# ── plan：规划节点 ───────────────────────────────────────────────────────────


def make_plan_node(deps: GraphDeps) -> Callable[[dict], dict]:
    """构造 plan 节点：Planner.plan → 落库一个 plan 步（规格 §8.6 表第 2 行）。

    Args:
        deps: 图依赖（planner 实例在闭包内调用）。

    Returns:
        已包事件发射的节点函数。
    """
    from codefix.llm.base_llm import LLMCallError  # 延迟导入防环

    def plan(state: dict) -> dict:
        """规划：调 Planner 产出 Plan 并落库里程碑步。

        Args:
            state: 全局状态（读 task/context/usage/step_idx）。

        Returns:
            增量 dict：plan/steps/step_idx/usage；LLM 彻底失败时改为
            last_observation 错误观察（走 reflect），不中断 Run。

        Raises:
            LLMCallError: 由 Planner 内部消化后按 §14 转错误观察（本函数
                捕获后返回错误增量，不外抛）。

        Side Effects:
            写 steps 表与事件流（plan 步 + llm_call 事件）。
        """
        task: Task = state["task"]
        context: ContextBundle = state.get("context", ContextBundle())
        try:
            result = deps.planner.plan(task, context)
            usage = state["usage"].add_tokens(
                _safe_prompt_tokens(deps.planner.last_response),
                _safe_completion_tokens(deps.planner.last_response),
                steps=0,
            )
            if deps.planner.last_response is not None:
                _emit_llm(deps, state, deps.planner.last_response)
        except LLMCallError as exc:
            # 吞掉并转错误观察：规划失败不应终止 Run，反思器决定下一步（§14）
            return {"last_observation": f"[ERROR] 规划失败: {exc}"}
        step = _step(state, NODE_PLAN, thought=result.rationale, observation=result.to_text())
        persist_step(deps, state, step)
        return {"plan": result, "steps": [step], "step_idx": step.idx, "usage": usage}

    return make_node_wrapper(NODE_PLAN, deps, plan)


# ── decide：决策节点（只选不执行） ────────────────────────────────────────────


def make_decide_node(deps: GraphDeps) -> Callable[[dict], dict]:
    """构造 decide 节点：LLM 选工具与参数，不执行（规格 §8.6 表第 4 行）。

    只取模型给出的第一个工具调用（多余的记日志忽略）；LLMCallError 转错误
    观察走 reflect，不中断 Run。

    Args:
        deps: 图依赖（llm 与角色化 registry 在闭包内调用）。

    Returns:
        已包事件发射的节点函数。
    """
    from codefix.llm.base_llm import LLMCallError

    def decide(state: dict) -> dict:
        """决策：LLM 选工具与参数，不执行。

        Args:
            state: 全局状态（读 task/plan/last_observation/usage/pending_tool_calls）。

        Returns:
            增量 dict：有调用时 {current_tool_call, messages, usage,
            pending_tool_calls}；无调用时 {current_tool_call: None,
            messages, usage, last_thought}——路由据此分流 guard 或
            reflect/report。带 tools 的调用若一次返回多个（真实 DeepSeek
            的常见行为），第一个作为本轮调用、其余进 pending 队列由后续
            轮次排空（不调 LLM、不丢弃——实测丢弃会让模型以为已执行而死
            循环烧预算）。

        Raises:
            LLMCallError: 由本函数捕获转错误观察（§14），不外抛不中断。

        Side Effects:
            发出 llm_call 事件；多调用时发出「已入队」提示事件。
        """
        # 强制调用优先（结构闸注入）：repairer 有补丁未验证被拒收报告时，
        # 结构闸直接预填 run_tests——验证不经过模型意愿（实测教训：口头的
        # 「必须先跑测试」在 temperature=0 下镇不住，模型会反复读文件/
        # git_diff 确认而不肯发 run_tests，把好补丁拖到烧光预算）。
        forced: ToolCall | None = state.get("force_tool_call")
        if forced is not None:
            return {
                "current_tool_call": forced,
                "force_tool_call": None,  # 一次性：消费后清空防重放
            }

        # 队列排空：上一轮缓存的多余调用直接出队执行——不花 LLM 调用，
        # 模型一次发出的成组意图（如 read + edit）得以完整兑现
        pending: list[ToolCall] = state.get("pending_tool_calls") or []
        if pending:
            return {
                "current_tool_call": pending[0],
                "pending_tool_calls": pending[1:],
            }

        task: Task = state["task"]
        template = deps.settings.load_prompt("executor", fallback=_EXECUTOR_FALLBACK)
        plan_text = state.get("plan", Plan()).to_text()
        observation = state.get("last_observation", "")
        # 防重复记忆：把最近已执行的工具步摘要进提示词。实测教训
        # （run-5032d475cfef）：decide 只看最后一轮观察时，temperature=0
        # 的模型会无限重复 read_file 烧光预算——「我已读过 8 遍」这一信号
        # 必须显式出现在提示词里才能打破循环。
        recent_text = _render_recent_calls(state.get("steps", []))
        # 观察过长时截尾：decide 关心最新现场，3000 字符足够且防提示词膨胀
        prompt = (
            template.replace("{task}", task.to_prompt())
            .replace("{plan}", plan_text)
            .replace("{observation}", observation[-3000:])
            .replace("{recent}", recent_text)
        )
        user_message = Message(role="user", content=prompt)
        # 内层角色职责强化（multiagent 实测病灶）：repairer 没有反思节点
        # 引导，temperature=0 下会无限读文件/跑测试而不肯动手修改——
        # 单 Agent 模式能修正是靠 reflect 每轮注入引导，这里以持久的
        # 正向流程链补齐（负向禁令实测会强化回避，改为一串「先做什么」）。
        if state.get("role") == "repairer":
            prompt = (
                prompt
                + "\n\n# 职责提醒（repairer 的标准流程）\n"
                "1. read_file 确认目标文件当前内容；\n"
                "2. 用 apply_patch 或 write_file 修改代码；\n"
                "3. 修改完成后**立即调用 run_tests 验证**；\n"
                "4. 测试通过后交报告。已读过的文件不要重复读取。"
            )
            user_message = Message(role="user", content=prompt)
        # 内层角色采样温度覆盖（实测 t007/t012 锁死病灶的根治尝试）：
        # 0 温度下首次输出决定命运——模型第一次发 read_file 后便锁死，
        # 诊断与答案都正确也不执行；修复是创造性动作，需要探索性。
        # 单 Agent 模式无 role，保持配置 temperature（默认 0.0）。
        chat_kwargs: dict[str, Any] = {}
        if state.get("role"):
            inner_temp = getattr(
                deps.settings.llm, "inner_temperature", None
            )
            if inner_temp is not None:
                chat_kwargs["temperature"] = inner_temp
        # 工具集收窄（仅 repairer）：读够之后只留写工具与测试工具——口头
        # 指令镇不住的「只读不写」死循环，用可见性层直接掐断
        schemas = deps.registry.schemas()
        if state.get("role") == "repairer":
            schemas, narrow_note = _narrow_repairer_schemas(state, schemas)
            if narrow_note:
                user_message = Message(
                    role="user", content=user_message.content + narrow_note
                )
        try:
            response = deps.llm.chat(
                [user_message], tools=schemas, **chat_kwargs
            )
        except LLMCallError as exc:
            # 吞掉转错误观察：不中断 Run，反思器决定重试或收尾（规格 §14）
            return {"last_observation": f"[ERROR] LLM 调用失败: {exc}", "current_tool_call": None}
        _emit_llm(deps, state, response)
        usage = state["usage"].add_tokens(
            response.prompt_tokens, response.completion_tokens, steps=0
        )
        new_messages: list[Message] = [user_message]
        calls = response.tool_calls
        # 多工具调用：第一个立即执行，其余入队待后续轮次排空（绝不静默
        # 丢弃——实测 DeepSeek 常一次发 2 个调用，丢弃第二个会让模型以为
        # 已执行而死循环烧光预算）
        if len(calls) > 1:
            deps.trace.emit(
                state.get("run_id", ""),
                "llm_call",
                {"note": "多余的 tool_calls 已入队待执行", "count": len(calls)},
                agent=state.get("role", ""),
            )
        if calls:
            call = calls[0]
            # assistant 消息带 tool_calls 进历史（audit 用）
            new_messages.append(
                Message(
                    role="assistant", content=response.content, tool_calls=_raw_calls(response)
                )
            )
            update: dict[str, Any] = {
                "current_tool_call": call,
                "messages": new_messages,
                "usage": usage,
            }
            if len(calls) > 1:
                update["pending_tool_calls"] = calls[1:]
            return update
        # 无工具调用：视为模型想表达文本（如自称完成），交反思器裁决
        new_messages.append(Message(role="assistant", content=response.content))
        return {
            "current_tool_call": None,
            "messages": new_messages,
            "usage": usage,
            "last_thought": response.content,
        }

    return make_node_wrapper(NODE_DECIDE, deps, decide)


def _raw_calls(response: ChatResponse) -> list[dict]:
    """把 ChatResponse.tool_calls 转回 OpenAI 原始格式（存进 assistant 消息）。

    Args:
        response: LLM 响应（取其 tool_calls 列表）。

    Returns:
        OpenAI 格式的 tool_calls dict 列表（id/name/arguments 字符串化），
        供 assistant Message.tool_calls 字段透传保存。
    """
    return [
        {
            "id": c.id,
            "type": "function",
            "function": {"name": c.name, "arguments": str(c.arguments)},
        }
        for c in response.tool_calls
    ]


def _render_recent_calls(steps: list[Step], limit: int = 6) -> str:
    """把最近的工具步渲染为防重复摘要（decide 提示词的 {recent} 段）。

    Args:
        steps: 轨迹步列表（steps 通道，含全部历史）。
        limit: 最多渲染最近多少个工具步（默认 6——足够暴露重复模式且
            不撑爆提示词）。

    Returns:
        形如「read_file(calc.py) → ok」的行序列；无工具步时输出占位文本
        （首轮调用时「还没有执行过任何工具」）。
    """
    tool_steps = [s for s in steps if s.tool][-limit:]
    if not tool_steps:
        return "（还没有执行过任何工具）"
    lines: list[str] = []
    for step in tool_steps:
        ok_text = "ok" if step.ok else "FAILED"
        args_brief = ", ".join(f"{k}={str(v)[:40]}" for k, v in list(step.args.items())[:2])
        lines.append(f"- {step.tool}({args_brief}) → {ok_text}")
    return "\n".join(lines)


# 收窄后保留的写/验证工具（repairer 的唯一前进方向）。触发条件见
# _narrow_repairer_schemas——注意判定必须「读过目标文件或重复确认过
# 同一文件」，只数读取次数会把探索式读取误杀成强制盲写（实测复盘）。
_WRITE_TOOLS: frozenset[str] = frozenset({"apply_patch", "write_file", "run_tests"})


def _read_paths_of(steps: list) -> list[str]:
    """从轨迹步提取成功 read_file 的目标路径（归一化：剥 ./ 前缀、统一斜杠）。

    Args:
        steps: 内层轨迹步列表（读 tool/args/ok 字段）。

    Returns:
        归一化路径列表（保持出现顺序）；失败读不计入。

    Example:
        无（内部助手，见 _narrow_repairer_schemas 的调用处）。
    """
    paths: list[str] = []
    for s in steps:
        if getattr(s, "tool", "") != "read_file" or not getattr(s, "ok", True):
            continue
        raw = str((getattr(s, "args", None) or {}).get("path", ""))
        normalized = raw.replace("\\", "/").removeprefix("./")
        paths.append(normalized)
    return paths


def _narrow_repairer_schemas(
    state: dict, schemas: list[dict]
) -> tuple[list[dict], str]:
    """repairer 读完目标就收窄工具集：只留写工具与 run_tests。

    实测教训（t007 真实轨迹，多轮复现）：repairer 连续 4 轮、24 步里
    20 步都是 read_file/search_code/list_dir，被重复锁死硬闸拦下后就换
    另一个只读工具绕，绕完继续读——**从不发写调用**。口头指令与 DENY
    提示都镇不住；根因是「可见性即可能性」：只要只读工具还在 schema 里，
    模型就会持续选「先确认内容」这个最安全动作。解法是权限层收窄。

    触发条件（v2，修 v1 的洞）：v1 只数「成功读 ≥2 次」——读两个无关
    文件也会被强制盲写（信息根本不够）。v2 要求读过**该读的东西**：

      a) 同一文件被成功读 ≥2 次：确认循环，与仓库大小无关的病理信号；
      b) 成功读 ≥2 次且至少读过一次指令/摘要里点名的文件：目标在手，
         继续读别的只是拖延。

    大仓库探索式各读一次、或读的全是无关文件 → 都不触发（保留探索
    空间）；已有成功写调用 → 不触发（进入验证阶段）。

    Args:
        state: 子图内部状态（读 steps/instruction/distilled）。
        schemas: 当前注册表的全部工具 schema。

    Returns:
        (收窄后的 schema 列表, 提示文本)；不触发时原样返回且提示为空。
        收窄后列表只剩 apply_patch / write_file / run_tests。

    Raises:
        无（判定性纯函数；注册表异常时放弃收窄防死锁）。

    Side Effects:
        无（纯函数；调用方 decide 负责把提示并入 prompt）。

    Example:
        >>> narrowed, note = _narrow_repairer_schemas(state, schemas)  # doctest: +SKIP
    """
    steps = state.get("steps", [])
    wrote_ok = any(
        getattr(s, "tool", "") in ("apply_patch", "write_file")
        and getattr(s, "ok", True)
        for s in steps
    )
    reads = _read_paths_of(steps)
    # 已写过（验证阶段）或总读取不足两次 → 都不收窄
    if wrote_ok or len(reads) < 2:
        return schemas, ""

    # 条件 a：同一文件重复确认（路径已归一，access.py 与 ./access.py 视为同文件）
    from collections import Counter

    re_read = any(count >= 2 for count in Counter(reads).values())

    # 条件 b：指令/摘要里点名的文件已被读过。文件名按 basename 匹配——
    # 指令里通常只写短名（access.py），模型可能带仓库前缀读同一文件
    if not re_read:
        import re as _re

        text = f"{state.get('instruction', '')}\n{state.get('distilled', '')}"
        named = {
            m.replace("\\", "/").rsplit("/", 1)[-1]
            for m in _re.findall(r"[\w./\\-]+\.\w{1,6}", text)
        }
        if not any(path.rsplit("/", 1)[-1] in named for path in reads):
            # 两个条件都不满足：读的是无关文件（或指令未点名任何文件）
            # ——信息可能还不够，保留全部工具让模型继续探索
            return schemas, ""

    narrowed = [
        s for s in schemas if s.get("function", {}).get("name") in _WRITE_TOOLS
    ]
    # 防御：收窄后若一个工具都不剩（注册表异常），保持原样避免死锁
    if not narrowed:
        return schemas, ""
    note = (
        "\n\n# 本轮可用工具已收窄\n"
        "你已读过目标文件（信息足够）。本轮只开放 apply_patch / write_file / "
        "run_tests——请立即用 apply_patch 或 write_file 落实修改，然后 run_tests 验证。"
    )
    return narrowed, note


# ── guard：审查节点 ───────────────────────────────────────────────────────────


def make_guard_node(deps: GraphDeps) -> Callable[[dict], dict]:
    """构造 guard 节点：五级校验（规格 §8.6 表第 5 行 / §8.8）。

    Args:
        deps: 图依赖（guard 实例在闭包内调用）。

    Returns:
        已包事件发射的节点函数。
    """

    def guard(state: dict) -> dict:
        """审查：对待执行调用做五级校验 + 重复锁死硬闸。

        Args:
            state: 全局状态（读 current_tool_call/steps 与全局 usage）。

        Returns:
            增量 dict：guard_decision；DENY 时附加 last_observation 错误文本
            （record 落库后 Agent 可见拒绝原因并反思）。

        Returns（补充说明）:
            重复锁死硬闸：与最近 3 个工具步「名字+参数」完全相同的调用
            直接 DENY——实测（t007 两轮复现）：temperature=0 的模型会
            连读同一文件十几遍烧光预算，五级校验对此无感，必须在观察
            里注入明确的破锁指令才能打断输出吸引子。

        Side Effects:
            无落库（结论由 record 持久化）。
        """
        call: ToolCall | None = state.get("current_tool_call")
        if call is None:
            # 理论不可达（decide 无调用走 reflect），防御性放行
            return {"guard_decision": GuardDecision(GuardAction.ALLOW, "")}
        decision = deps.guard.check(call.name, call.arguments, state["usage"])
        # 重复锁死硬闸：五级校验放行后，再看是否在原地打转
        if decision.allowed:
            import json as _json

            call_key = (call.name, _json.dumps(call.arguments, sort_keys=True, ensure_ascii=False))
            recent = [s for s in state.get("steps", []) if s.tool][-_REPEAT_DENY_THRESHOLD:]
            if len(recent) >= _REPEAT_DENY_THRESHOLD and all(
                (s.tool, _json.dumps(s.args, sort_keys=True, ensure_ascii=False)) == call_key
                for s in recent
            ):
                reason = (
                    f"重复锁死硬闸：{call.name}({call.arguments}) 已连续执行 "
                    f"{len(recent) + 1} 次完全相同——你在原地打转。改变策略："
                    "下一步必须调用 apply_patch 或 write_file 修改文件"
                    "（已读过的文件不要再读，未改代码前不要跑测试）"
                )
                return {
                    "guard_decision": GuardDecision(GuardAction.DENY, reason),
                    "last_observation": f"[ERROR] Guard 拒绝: {reason}",
                }
        # DENY 时立即写错误观察：Agent 在 record 之后能看到拒绝原因并反思
        extra: dict[str, Any] = {}
        if decision.denied:
            extra["last_observation"] = f"[ERROR] Guard 拒绝: {decision.reason}"
        return {"guard_decision": decision, **extra}

    return make_node_wrapper(NODE_GUARD, deps, guard)


# ── approval：审批节点（interrupt 挂起） ─────────────────────────────────────


def make_approval_node(deps: GraphDeps) -> Callable[[dict], dict]:
    """构造 approval 节点（规格 §8.9）。

    有 Checkpointer：interrupt(payload) 挂起，由 AgentRunner 捕获 __interrupt__
    交 ApprovalGate 决策后 Command(resume=...) 恢复；
    无 Checkpointer：同步调 ApprovalGate.request（阻塞问询）。
    两条路径都必须落库 approvals 表（CLI 与 Streamlit 共用状态）。

    Args:
        deps: 图依赖（审批门与 adapter 在闭包内调用）。

    Returns:
        已包事件发射的节点函数。
    """

    def approval(state: dict) -> dict:
        """审批：危险工具挂起等人工决策（interrupt 或同步问询）。

        Args:
            state: 全局状态（读 current_tool_call/run_id/step_idx）。

        Returns:
            增量 dict：批准 {approval_decision: True}；拒绝
            {approval_decision: False, last_observation: 错误观察}。

        Raises:
            GraphInterrupt: 有 Checkpointer 时 interrupt() 内部抛出——由
                LangGraph 捕获挂起，Runner 决策后 resume 到本行之后。

        Side Effects:
            写 approvals 表（PENDING→APPROVED/REJECTED）；发审批事件 ×2。
        """
        call: ToolCall = state["current_tool_call"]
        req = ApprovalRequest(
            run_id=state.get("run_id", ""),
            step_idx=state.get("step_idx", -1) + 1,
            tool=call.name,
            args=call.arguments,
        )
        # 落审批单（PENDING）：Streamlit 侧据此展示并写回决策
        deps.store.create_approval(req)
        deps.trace.emit(
            req.run_id,
            "approval_request",
            {"tool": req.tool, "args": req.args, "idx": req.step_idx},
            agent=state.get("role", ""),
        )
        if deps.has_checkpointer:
            # interrupt() 是 LangGraph 挂起原语：抛 GraphInterrupt 后图暂停，
            # 状态由 Checkpointer 保存；Runner 捕获 __interrupt__ 交人工决策
            from langgraph.types import interrupt

            payload = deps.approval_adapter.build_interrupt_payload(req)
            resume_value = interrupt(payload)
            approved = deps.approval_adapter.parse_resume(resume_value)
        else:
            # 无持久化环境（测试/内存模式）：同步问询审批门
            approved = bool(deps.approval_gate.request(req))
        # 决策落库：CLI 与 Dashboard 共用同一 approvals 表状态
        deps.store.resolve_approval(req.run_id, req.step_idx, approved, by="human")
        deps.trace.emit(
            req.run_id,
            "approval_decision",
            {"tool": req.tool, "approved": approved, "decided_by": "human", "idx": req.step_idx},
            agent=state.get("role", ""),
        )
        if approved:
            return {"approval_decision": True}
        # 拒绝：写错误观察，Agent 反思后换策略（AC5）
        return {
            "approval_decision": False,
            "last_observation": f"[ERROR] 人工审批拒绝执行 {call.name}",
        }

    return make_node_wrapper(NODE_APPROVAL, deps, approval)


# ── execute：执行节点 ─────────────────────────────────────────────────────────


def make_execute_node(deps: GraphDeps) -> Callable[[dict], dict]:
    """构造 execute 节点：真正调工具（规格 §8.6 表第 7 行）。

    Args:
        deps: 图依赖（registry.execute 在闭包内调用，Guard 已放行）。

    Returns:
        已包事件发射的节点函数。
    """

    def execute(state: dict) -> dict:
        """执行：真正调用工具（经 Guard 放行或审批批准）。

        Args:
            state: 全局状态（读 current_tool_call）。

        Returns:
            增量 dict：last_observation；run_tests 附 last_test_ok；finish 附
            done/final_output；写文件类附 patches（add 合并）；操作性字段
            last_elapsed_ms / last_tool_ok 供 record 取走。

        Side Effects:
            真实执行工具（改文件/跑命令）；发 tool_call 事件。
        """
        call: ToolCall = state["current_tool_call"]
        run_id = state.get("run_id", "")
        deps.trace.emit(
            run_id,
            "tool_call",
            {"tool": call.name, "args": call.arguments},
            agent=state.get("role", ""),
        )
        started = now_ms()
        result = deps.registry.execute(call.name, call.arguments)
        elapsed = now_ms() - started
        observation = result.to_observation()
        update: dict[str, Any] = {"last_observation": observation}
        # run_tests：测试即奖励——meta.test_ok 是成功判定的唯一权威来源
        if call.name == "run_tests" and "test_ok" in result.meta:
            update["last_test_ok"] = bool(result.meta["test_ok"])
        # finish：Agent 主动收尾，done=True 触发 record→finalize
        if call.name == "finish":
            update["done"] = True
            update["final_output"] = str(call.arguments.get("summary", ""))
        # 写文件类工具：meta.diff 是补丁证据，累积进 patches
        if call.name in ("write_file", "apply_patch") and result.meta.get("diff"):
            patch_entry = {
                "file": str(call.arguments.get("path", "")),
                "diff": result.meta["diff"],
            }
            update["patches"] = [patch_entry]
            # 补丁证据落 patches 表（规格 §8.11）：Dashboard 的 Diff 页
            # 读这张表——历史上 save_patch 只有定义无人调用，Diff 页
            # 一直空着（RunResult 通道有数据所以 CLI 没暴露此缺口）
            deps.store.save_patch(
                state.get("run_id", ""),
                state.get("step_idx", -1) + 1,
                str(call.arguments.get("path", "")),
                str(result.meta["diff"]),
            )
        update["last_elapsed_ms"] = elapsed
        update["last_tool_ok"] = result.ok
        return update

    return make_node_wrapper(NODE_EXECUTE, deps, execute)


# ── record：落库节点 ──────────────────────────────────────────────────────────


def make_record_node(deps: GraphDeps) -> Callable[[dict], dict]:
    """构造 record 节点：把工具步写入 RunStore/JSONL 并清理本轮状态。

    增量含 steps / step_idx+1 / 清空 current_tool_call；工具观察同时以
    tool 消息形式追加进 messages（audit 与下轮 decide 可见）。

    Args:
        deps: 图依赖（store/trace 在闭包内调用）。

    Returns:
        已包事件发射的节点函数。
    """

    def record(state: dict) -> dict:
        """落库：把工具步写入 steps 表与事件流，并清空本轮调用状态。

        Args:
            state: 全局状态（读 current_tool_call/guard_decision/usage）。

        Returns:
            增量 dict：steps（add 合并）、step_idx+1、current_tool_call=None、
            usage（Guard.record 已 +1 步）、messages（tool 观察消息）。

        Side Effects:
            写 steps 表一行 + tool_result 事件（AC17 双写约定）。
        """
        call: ToolCall | None = state.get("current_tool_call")
        usage: Usage = state["usage"]
        # Guard.record 记账步数（预算步数以「已 record 的工具步数」为准）
        deps.guard.record(usage, tokens=0, steps=1)
        if call is None:
            # 防御分支：理论上 record 只在有工具调用时到达
            return {"current_tool_call": None, "usage": usage}
        decision: GuardDecision | None = state.get("guard_decision")
        denied = decision is not None and decision.denied
        rejected = not state.get("approval_decision", True)
        observation = state.get("last_observation", "")
        # ok 判定：DENY/拒绝路径未真正执行 → False；执行过看工具退出结果
        ok = False if (denied or rejected) else bool(state.get("last_tool_ok", True))
        thought = _last_assistant_thought(state)
        step = _step(
            state,
            NODE_RECORD,
            agent=state.get("role", ""),
            thought=thought,
            tool=call.name,
            args=call.arguments,
            observation=observation,
            ok=ok,
            elapsed_ms=state.get("last_elapsed_ms", 0),
        )
        persist_step(deps, state, step, agent=state.get("role", ""))
        new_messages = [
            Message(
                role="tool", content=observation[-2000:], tool_call_id=call.id, name=call.name
            )
        ]
        return {
            "steps": [step],
            "step_idx": step.idx,
            "current_tool_call": None,
            "messages": new_messages,
            "usage": usage,
        }

    return make_node_wrapper(NODE_RECORD, deps, record)


def _last_assistant_thought(state: dict) -> str:
    """从消息流里取最后一条 assistant 文本作为本步 thought（截 500 字符）。

    Args:
        state: 全局状态（读 messages 通道）。

    Returns:
        最后一条非空 assistant 文本的前 500 字符；没有时空串
        （thought 列允许为空）。
    """
    messages: list[Message] = state.get("messages", [])
    # 逆序找：工具观察消息排在 assistant 之后，倒扫第一个即本轮决策文本
    for message in reversed(messages):
        if message.role == "assistant" and message.content:
            return message.content[:500]
    return ""


# ── reflect：反思节点 ──────────────────────────────────────────────────────────


def make_reflect_node(deps: GraphDeps) -> Callable[[dict], dict]:
    """构造 reflect 节点：反思 → replan/继续/收尾 路由依据（规格 §8.7）。

    Args:
        deps: 图依赖（reflector 实例在闭包内调用）。

    Returns:
        已包事件发射的节点函数。
    """
    from codefix.llm.base_llm import LLMCallError

    def reflect(state: dict) -> dict:
        """反思：分析最近观察，产出 replan/继续/收尾 的路由依据。

        Args:
            state: 全局状态（读 task/steps/last_observation/usage）。

        Returns:
            增量 dict：reflection/steps/step_idx/usage/last_observation——
            反思结论（analysis + next_action）拼回观察通道，下一轮 decide
            的 {observation} 能看到「该做什么」的引导；LLM 彻底失败时改为
            错误观察增量，不中断 Run。

        Raises:
            LLMCallError: 由本函数捕获转错误观察（§14），不外抛。

        Side Effects:
            写 steps 表与事件流（reflect 里程碑步 + llm_call 事件）。
        """
        task: Task = state["task"]
        history: list[Step] = state.get("steps", [])
        observation = state.get("last_observation", "")
        try:
            result: Reflection = deps.reflector.reflect(task, history, observation)
            usage = state["usage"].add_tokens(
                _safe_prompt_tokens(deps.reflector.last_response),
                _safe_completion_tokens(deps.reflector.last_response),
                steps=0,
            )
            if deps.reflector.last_response is not None:
                _emit_llm(deps, state, deps.reflector.last_response)
        except LLMCallError as exc:
            # 吞掉转错误观察：反思的解析回退在 Reflector 内部完成；这里的
            # 异常只来自 LLM 层彻底失败（重试耗尽），由后续轮次自然处理
            return {"last_observation": f"[ERROR] 反思失败: {exc}"}
        step = _step(
            state, NODE_REFLECT, thought=result.analysis, observation=result.next_action
        )
        persist_step(deps, state, step)
        # reflect → decide 的信息通道：把反思结论回流进观察文本。实测教训
        # （run-142fc667457b）：若只存 reflection 而不进观察，decide 的提示
        # 词只有上一轮工具输出，模型收不到「该打补丁了」的引导，会无限
        # 重复读文件烧光预算。
        guided = (
            f"{observation}\n[反思] {result.analysis}\n[下一步意图] {result.next_action}"
        )
        return {
            "reflection": result,
            "last_observation": guided[-3000:],
            "steps": [step],
            "step_idx": step.idx,
            "usage": usage,
        }

    return make_node_wrapper(NODE_REFLECT, deps, reflect)


# ── finalize：结算节点 ───────────────────────────────────────────────────────


def make_finalize_node(deps: GraphDeps) -> Callable[[dict], dict]:
    """构造 finalize 节点：算 RunResult 落库（规格 §8.6 表最后一行）。

    成功判定（测试即奖励）：last_test_ok=True → DONE/success；
    预算耗尽优先改判 BUDGET_EXCEEDED / TIMEOUT（AC7）。

    Args:
        deps: 图依赖（guard 的预算判定与 store 结算在闭包内调用）。

    Returns:
        已包事件发射的节点函数。
    """

    def finalize(state: dict) -> dict:
        """结算：判定终态、算 RunResult 落库并发出 run_end 事件。

        Args:
            state: 全局状态（读 usage/last_test_ok/critic_approved/patches）。

        Returns:
            增量 dict：done/status/final_output/run_result（Runner 提取）
            /steps/step_idx。

        Side Effects:
            写 runs 表（finish_run）+ run_end 事件 + finalize 里程碑步。
        """
        usage: Usage = state["usage"]
        exhausted, reason = deps.guard.is_exhausted(usage)
        # 成功判定（测试即奖励）：multiagent 模式叠加 critic 一票否决权
        # （规格 §8.10.4：测试仍是最高裁判；critic 只有否决权没有通过权）
        success = bool(state.get("last_test_ok", False))
        if deps.mode == "multiagent":
            success = success and bool(state.get("critic_approved", False))
        # 状态判定顺序：预算耗尽的标记优先于 DONE/FAILED（AC7）
        if usage.steps >= deps.settings.agent.max_steps:
            status = "BUDGET_EXCEEDED"
        elif "token 预算" in reason:
            status = "BUDGET_EXCEEDED"
        elif "墙钟超时" in reason:
            status = "TIMEOUT"
        elif success:
            status = "DONE"
        else:
            status = "FAILED"
        # 收尾文本：给 CLI/评估看的终止原因。判定顺序：成功文案优先于
        # finish 文案——测试通过即成功，无论模型是否主动调了 finish。
        if success:
            final_output = state.get("final_output", "") or "测试通过，任务完成"
        elif state.get("done"):
            final_output = state.get("final_output", "") or "Agent 主动结束，但测试未通过"
        elif exhausted:
            final_output = f"预算耗尽终止: {reason}"
        else:
            final_output = state.get("final_output", "") or "任务结束（测试未通过）"
        usage_by_agent = {
            role: u.to_dict() for role, u in state.get("usage_by_agent", {}).items()
        }
        result = RunResult(
            run_id=state.get("run_id", ""),
            status=status,
            success=success,
            steps=usage.steps,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=estimate_cost(
                usage.prompt_tokens, usage.completion_tokens, deps.settings
            ),
            duration_ms=usage.elapsed_ms,
            final_output=final_output,
            patches=state.get("patches", []),
            usage_by_agent=usage_by_agent,
        )
        deps.store.finish_run(result.run_id, result)
        deps.trace.emit(
            result.run_id,
            "run_end",
            {
                "status": status,
                "success": success,
                "steps": usage.steps,
                "tokens": usage.total_tokens,
                "cost_usd": result.cost_usd,
                "usage_by_agent": usage_by_agent,
            },
        )
        step = _step(state, NODE_FINALIZE, observation=final_output, ok=success)
        persist_step(deps, state, step)
        return {
            "done": True,
            "status": status,
            "final_output": final_output,
            "run_result": result,
            "steps": [step],
            "step_idx": step.idx,
        }

    return make_node_wrapper(NODE_FINALIZE, deps, finalize)


# ── 路由函数（条件边，规格 §8.6 条件边表） ───────────────────────────────────


def route_after_diagnose(state: dict) -> str:
    """条件边 1：plan_execute → plan；react → decide。

    Args:
        state: 全局状态（读 mode）。

    Returns:
        目标节点名：plan_execute 模式先规划再决策；react 直达 decide。
    """
    return NODE_PLAN if state.get("mode") == "plan_execute" else NODE_DECIDE


def route_after_decide(state: dict) -> str:
    """条件边 2：有工具调用 → guard；无调用 → reflect。

    Args:
        state: 全局状态（读 current_tool_call）。

    Returns:
        目标节点名：有调用走安全闸门；无调用（模型只输出文本）交反思裁决。
    """
    return NODE_GUARD if state.get("current_tool_call") is not None else NODE_REFLECT


def route_after_guard(state: dict) -> str:
    """条件边 3：NEED_APPROVAL → approval；ALLOW → execute；DENY → record。

    Args:
        state: 全局状态（读 guard_decision）。

    Returns:
        目标节点名：三态分流（审批/执行/落库拒绝观察）。
    """
    decision = state.get("guard_decision")
    if decision is None or decision.allowed:
        return NODE_EXECUTE
    if decision.needs_approval:
        return NODE_APPROVAL
    return NODE_RECORD


def route_after_approval(state: dict) -> str:
    """条件边 4：批准 → execute；拒绝 → record。

    Args:
        state: 全局状态（读 approval_decision）。

    Returns:
        目标节点名：批准放行执行；拒绝落库错误观察供反思换策略（AC5）。
    """
    return NODE_EXECUTE if state.get("approval_decision", False) else NODE_RECORD


def route_after_record(state: dict) -> str:
    """条件边 6：done/测试通过 → finalize；pending 队列非空 → decide；否则 reflect。

    Args:
        state: 全局状态（读 done/last_test_ok/pending_tool_calls）。

    Returns:
        目标节点名：finish 或测试通过即结算；模型上轮的多余调用还在队列
        里则继续排空（不空转一轮反思）；否则进入反思循环。
    """
    if state.get("done") or state.get("last_test_ok"):
        return NODE_FINALIZE
    if state.get("pending_tool_calls"):
        # 队列未空：直接回 decide 出队执行（该路径不消耗 LLM 调用）
        return NODE_DECIDE
    return NODE_REFLECT


def route_after_reflect(deps: GraphDeps) -> Callable[[dict], str]:
    """构造条件边 7：预算耗尽优先；否则按 should_replan 分流。

    预算耗尽检查放这里（而非 reflect 内部）是因为路由判据必须与 Guard 同源，
    防止「guard 判耗尽、reflect 判继续」的不一致死循环（§8.6 record 行注）。

    Args:
        deps: 图依赖（guard 在闭包内做预算判定）。

    Returns:
        路由函数 route(state) -> 节点名。
    """

    def route(state: dict) -> str:
        """反思后路由：预算耗尽 → finalize；should_replan → plan；否则 decide。

        Args:
            state: 全局状态（读 usage 与 reflection）。

        Returns:
            目标节点名（NODE_PLAN / NODE_DECIDE / NODE_FINALIZE 之一）。
        """
        exhausted, _ = deps.guard.is_exhausted(state["usage"])
        if exhausted:
            return NODE_FINALIZE
        if state.get("reflection") is not None and state["reflection"].should_replan:
            return NODE_PLAN
        return NODE_DECIDE

    return route


# ── 回退提示词（executor.txt 缺失时兜底，与 §10.2 同义） ──────────────────────


_EXECUTOR_FALLBACK = """你是 CodeFix Agent 的执行器。通过工具调用一步步完成代码修复任务。

# 任务信息
{task}

# 当前计划
{plan}

# 最近的观察结果
{observation}

# 最近已执行的工具调用（防重复——同样的调用不要再发）
{recent}

每次只做一件事：读文件、搜索、打补丁或跑测试。已读过的文件不要重复读取，
确认内容后立即用 apply_patch 或 write_file 修改。改后必跑测试。
任务完成时调用 finish 工具并给出总结。"""
