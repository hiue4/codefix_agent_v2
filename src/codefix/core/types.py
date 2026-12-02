"""领域数据模型——整个项目唯一的跨模块通信契约（规格 §7）。

架构位置：本模块位于最底层（领域层），被 core/、llm/、tools/、context/、memory/、
store/、hitl/、sandbox/、cli/、dashboard/、eval/ 全部上层模块依赖；本模块不依赖
任何上层模块。它是「分层依赖约束」（规格 §4.1）的锚点：模块间只通过本文件的数据
模型与公开接口交互。

依赖边界：仅允许依赖标准库（dataclasses / enum / typing / uuid / time / json）；
禁止依赖 LangGraph / LangChain / 任何 provider SDK / 任何本项目其它模块。

关键概念：
    - 「数据类契约」：所有跨模块传值一律使用本文件的 @dataclass 实例，禁止各模块
      私造同名结构，防止字段漂移。
    - 「中文 docstring」：规格 §16.2 要求全部模型带中文 docstring，读者无需翻规格
      即可理解字段语义。
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

# ──────────────────────────────────────────────────────────────────────────────
# 枚举（规格 §7.1）
# ──────────────────────────────────────────────────────────────────────────────


class RunStatus(StrEnum):
    """Run 的终态。

    成功判定只看测试命令退出码（测试即奖励），与 LLM 自称无关。
    """

    DONE = "DONE"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"


class AgentMode(StrEnum):
    """运行模式（--mode），决定 LangGraph 图的形态（规格 §1.1）。"""

    REACT = "react"
    PLAN_EXECUTE = "plan_execute"
    MULTIAGENT = "multiagent"


class ApprovalMode(StrEnum):
    """审批模式：auto 自动批准；manual 人工确认（HITL）。"""

    AUTO = "auto"
    MANUAL = "manual"


class GuardAction(StrEnum):
    """Guard 校验的三态结论：放行 / 拒绝 / 需人工审批。"""

    ALLOW = "ALLOW"
    DENY = "DENY"
    NEED_APPROVAL = "NEED_APPROVAL"


class ApprovalStatus(StrEnum):
    """审批单状态机：PENDING → APPROVED / REJECTED。"""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class CheckpointerKind(StrEnum):
    """LangGraph Checkpointer 装配类型：sqlite 持久化 / memory 测试用 / none 关闭。"""

    SQLITE = "sqlite"
    MEMORY = "memory"
    NONE = "none"


class Role(StrEnum):
    """multiagent 模式下的角色名。supervisor 主管，其余三个为子 Agent。"""

    SUPERVISOR = "supervisor"
    LOCATOR = "locator"
    REPAIRER = "repairer"
    CRITIC = "critic"


def new_id(prefix: str = "") -> str:
    """生成 12 位十六进制随机 id，可选前缀（形如 run-xxxxxxxxxxxx）。

    Args:
        prefix: 可选前缀（通常带连字符，如 "run-"）。

    Returns:
        形如 "{prefix}xxxxxxxxxxxx" 的字符串；prefix 通常带连字符，如
        new_id("run-") → "run-1a2b3c4d5e6f"。12 位十六进制足够避免单机碰撞。
    """
    body = uuid.uuid4().hex[:12]
    return f"{prefix}{body}"


# ──────────────────────────────────────────────────────────────────────────────
# 基础模型（规格 §7.2）
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class Message:
    """LLM 对话消息，结构与 OpenAI chat 消息一一对应。

    Attributes:
        role: system | user | assistant | tool 四者之一。
        content: 消息正文；tool 角色时为工具观察结果文本。
        tool_call_id: role=tool 时必填，对应 assistant 消息里某次工具调用的 id；
            LLM 协议要求观察必须能回溯到具体调用。
        name: role=tool 时可选的工具名，便于多工具并行时区分来源。
    """

    role: str
    content: str
    tool_call_id: str = ""
    name: str = ""
    # 额外字段：assistant 消息可能携带工具调用请求（OpenAI 格式原样存放）
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ToolCall:
    """一次待执行的工具调用请求（decide 产出、guard 审查、execute 执行）。"""

    id: str = ""
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatResponse:
    """LLM 单轮响应的统一封装，屏蔽不同 provider 的返回差异。

    Attributes:
        content: 文本回复（可能为空，当模型只发工具调用时）。
        tool_calls: 模型请求的工具调用列表（可能为空）。
        model: 实际使用的模型名（回显用）。
        usage: provider 原样返回的用量 dict（prompt_tokens / completion_tokens）。
        raw: provider 原始响应对象，调试用；禁止跨模块依赖其结构。
    """

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    raw: Any = None

    @property
    def prompt_tokens(self) -> int:
        """提示词 token 数；provider 未返回时为 0。

        Returns:
            int（0 表示 provider 未上报）。

        Args:
            无（property；仅读 self.usage）。
    """
        return int(self.usage.get("prompt_tokens", 0) or 0)

    @property
    def completion_tokens(self) -> int:
        """补全 token 数；provider 未返回时为 0。

        Returns:
            int（0 表示 provider 未上报）。

        Args:
            无（property；仅读 self.usage）。
    """
        return int(self.usage.get("completion_tokens", 0) or 0)

    @property
    def total_tokens(self) -> int:
        """总 token 数 = 提示 + 补全。

        Returns:
            prompt_tokens + completion_tokens。

        Args:
            无（property；仅读 self 字段）。
    """
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ToolResult:
    """工具执行结果。

    Attributes:
        ok: 是否成功（退出码 0 / 未抛异常）。
        output: 已按 agent.max_output_chars 截断的输出文本。
        error: 失败原因摘要（ok=False 时非空）。
        meta: 机器可读键值，如 run_tests 的 {"test_ok": bool, "exit_code": int}。
    """

    ok: bool = True
    output: str = ""
    error: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_observation(self) -> str:
        """渲染为回传给 Agent 的观察文本。

        Args:
            无（仅读 self 字段）。

        Returns:
            成功时返回 output；失败时返回 "[ERROR] {error}"（若 output 亦有内容，
            附加在错误行之后，保住现场信息供反思）。
        """
        if self.ok:
            return self.output
        text = f"[ERROR] {self.error}".strip()
        if self.output:
            text = f"{text}\n{self.output}"
        return text


@dataclass
class Task:
    """待修复任务：一个仓库 + 一条失败测试命令（+ 可选描述）。"""

    repo_path: str = ""
    test_command: str = ""
    description: str = ""
    task_id: str = ""

    def to_prompt(self) -> str:
        """渲染为提示词中的任务信息文本块。

        Args:
            无（仅读 self 字段）。

        Returns:
            多行文本，含测试命令 / Issue 描述 / 任务 ID。仓库路径刻意**不**
            展示绝对原文——工具已绑定仓库根，Agent 的 path 参数一律相对；
            实测把绝对路径放进任务信息会诱导模型把它拼进工具参数（触发
            Guard 越界 DENY 后陷入读文件循环的病灶），因此改述为「已挂载
            为当前工作目录」。被 diagnose 之后所有调 LLM 的节点复用。
        """
        lines = [
            "- 仓库: 已挂载为当前工作目录（工具 path 参数一律用相对路径，如 calc.py）",
            f"- 测试命令: {self.test_command}",
        ]
        if self.description:
            lines.append(f"- Issue 描述: {self.description}")
        if self.task_id:
            lines.append(f"- 任务 ID: {self.task_id}")
        return "\n".join(lines)


@dataclass
class Plan:
    """Planner 产出的修复计划。"""

    steps: list[str] = field(default_factory=list)
    rationale: str = ""

    def to_text(self) -> str:
        """渲染为编号计划文本（1. xxx / 2. xxx），塞进 executor 提示词。

        Args:
            无（仅读 self 字段）。

        Returns:
            rationale（若有）+ 编号步骤行；空计划渲染为「（无计划）」——
            react 模式无 plan 节点时 executor 依赖该占位保持提示词完整。
        """
        if not self.steps:
            return "（无计划）"
        body = "\n".join(f"{i}. {s}" for i, s in enumerate(self.steps, 1))
        head = f"{self.rationale}\n" if self.rationale else ""
        return f"{head}{body}"


@dataclass
class Reflection:
    """Reflector 产出的反思结论，决定走 replan / 继续 / 收尾。"""

    analysis: str = ""
    next_action: str = ""
    should_replan: bool = False


@dataclass
class Usage:
    """预算账本：全局唯一权威用量记录（Guard 据此判定预算耗尽）。

    Attributes:
        steps: 已消耗的轨迹步数（record 节点每步 +1）。
        prompt_tokens / completion_tokens: 全部 LLM 调用的累计 token。
        started_at: Run 开始的 Unix 时间戳（秒）。
        elapsed_ms: 最近一次刷新时的墙钟耗时（毫秒）。
    """

    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    started_at: float = field(default_factory=lambda: time.time())
    elapsed_ms: int = 0

    @property
    def total_tokens(self) -> int:
        """总 token 数 = 提示 + 补全，与 Guard.max_tokens 比较。

        Returns:
            prompt_tokens + completion_tokens。

        Args:
            无（property；仅读 self 字段）。
    """
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 可存 dict。

        Args:
            无（仅读 self 字段）。

        Returns:
            含 steps/prompt_tokens/completion_tokens/total_tokens/elapsed_ms
            的 dict——runs 表 result 字段与 RunResult.usage_by_agent 都用它。
        """
        return {
            "steps": self.steps,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_ms": self.elapsed_ms,
        }

    def add_tokens(self, prompt: int, completion: int, *, steps: int = 1) -> Usage:
        """就地累加一次 LLM 调用的用量并刷新墙钟耗时。

        Args:
            prompt: 该次调用的提示 token 数。
            completion: 该次调用的补全 token 数。
            steps: 该次计数折叠的步数（默认 1；supervisor 派活按 1 计）。

        Returns:
            返回 self 自身，便于链式书写 usage.add_tokens(p, c).add_tokens(...)。
        """
        self.steps += steps
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.elapsed_ms = int((time.time() - self.started_at) * 1000)
        return self


@dataclass
class GuardDecision:
    """Guard 四级校验（预算→路径→命令→审批）的结论。"""

    action: GuardAction = GuardAction.ALLOW
    reason: str = ""

    @property
    def allowed(self) -> bool:
        """是否放行（只有 ALLOW 为真）。

        Returns:
            bool；DENY/NEED_APPROVAL 均为 False。

        Args:
            无（property；仅读 self.action）。
    """
        return self.action == GuardAction.ALLOW

    @property
    def denied(self) -> bool:
        """是否拒绝。

        Returns:
            bool；仅 action == DENY 为真。

        Args:
            无（property；仅读 self.action）。
    """
        return self.action == GuardAction.DENY

    @property
    def needs_approval(self) -> bool:
        """是否需要人工审批后才能执行。

        Returns:
            bool；仅 action == NEED_APPROVAL 为真。

        Args:
            无（property；仅读 self.action）。
    """
        return self.action == GuardAction.NEED_APPROVAL


@dataclass
class ContextBundle:
    """无 RAG 上下文包：traceback 栈帧 + 文件内容 + 仓库大纲。

    Attributes:
        files: 路径 → 文件内容（已按优先级与预算裁剪）。
        repo_map: 每个 .py 文件的类/函数签名大纲文本。
        traceback_targets: 失败测试 traceback 指向的文件列表（第一优先信号）。
        notes: 其它补充说明（如初诊测试输出摘要）。
    """

    files: dict[str, str] = field(default_factory=dict)
    repo_map: str = ""
    traceback_targets: list[str] = field(default_factory=list)
    notes: str = ""

    def to_prompt(self, max_chars: int = 60000) -> str:
        """渲染为提示词中的代码上下文文本块，总长不超过 max_chars。

        Args:
            max_chars: 渲染结果的字符预算（默认 60000，来自调用方设置）。

        Returns:
            优先级顺序：traceback 目标 → 文件内容 → 仓库大纲 → notes；
            超预算时按此顺序从尾部裁剪（最低优先级先丢）。
        """
        parts: list[str] = []
        if self.traceback_targets:
            parts.append("# traceback 指向的文件\n" + "\n".join(self.traceback_targets))
        for path, content in self.files.items():
            parts.append(f"# 文件: {path}\n{content}")
        if self.repo_map:
            parts.append(f"# 仓库大纲\n{self.repo_map}")
        if self.notes:
            parts.append(f"# 备注\n{self.notes}")
        text = "\n\n".join(parts)
        # 超预算时硬截断：宁可丢尾部细节也不撑爆 token 预算
        return text[:max_chars]

    @property
    def changed_hint(self) -> str:
        """已含文件路径的提示串（供 reflect 判断「上下文里有什么」）。

        Returns:
            逗号连接的文件路径串；空包时为空串。

        Args:
            无（property；仅读 self.files）。
    """
        return ", ".join(self.files.keys())


@dataclass
class ApprovalRequest:
    """一单人工审批请求（approval 节点 interrupt 时挂起、approvals 表落库）。"""

    run_id: str = ""
    step_idx: int = 0
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────────────
# Step 与 AgentReport（规格 §7.3）
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class Step:
    """轨迹中的一步。

    Attributes:
        idx: 步号（Run 内从 0 递增；multiagent 子图与父图共用同一序列）。
        state: 写入该步的图节点名（§5.3 语义约定），既是节点名也是轨迹类别，
            取值为 diagnose/plan/decide/guard/approval/execute/record/reflect/
            finalize/supervisor/report 之一。
        agent: multiagent 模式下产出该步的角色名；单 Agent 模式为空串。
        thought: 该步的思考/理由（LLM 内容或规则摘要）。
        tool: 调用的工具名；非工具步为空串。
        args: 工具参数原样存档（JSON 序列化落库）。
        observation: 工具观察结果文本（已截断）。
        ok: 该步是否成功（工具退出码 / 解析成败）。
        elapsed_ms: 该步耗时（毫秒）。
        tokens: 该步消耗的 token（提示+补全）。
    """

    idx: int
    state: str
    agent: str = ""
    thought: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    elapsed_ms: int = 0
    tokens: int = 0


@dataclass
class AgentReport:
    """子 Agent 交回 Supervisor 的结构化报告（multiagent 模式的通信契约）。

    子 Agent 之间的信息只通过本结构传递；Supervisor 决定把哪些内容蒸馏进
    下一次派活的 instruction（信息由主管裁剪，规格 §4.3 第 4 条）。

    Attributes:
        agent: 产出角色：locator | repairer | critic。
        status: ok | failed（报告解析失败回退时为 failed）。
        summary: 给主管和下一个 Agent 看的一段话。
        data: 机器可读键值；各角色必含键规格见下方注释。
        evidence: 依据（引用了哪些文件/输出），防幻觉。
    """

    agent: str
    status: str = "ok"
    summary: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    evidence: str = ""

    # 各角色 data 字段的必含键（report 节点负责填充，reports.py 负责校验）：
    # locator.data  = {"suspect_files": [...], "root_cause": "...", "traceback_targets": [...]}
    # repairer.data = {"patched_files": [...], "test_passed": bool, "test_output_tail": "..."}
    # critic.data   = {"verdict": "approve" | "reject", "reasons": [...],
    #                  "touched_test_files": bool}

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 可存 dict（agent_report 事件与落库用）。

        Args:
            无（仅读 self 字段）。

        Returns:
            {"agent","status","summary","data","evidence"} 五键 dict。
        """
        return {
            "agent": self.agent,
            "status": self.status,
            "summary": self.summary,
            "data": self.data,
            "evidence": self.evidence,
        }


# ──────────────────────────────────────────────────────────────────────────────
# RunResult（规格 §7.4）
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class RunResult:
    """一次 Run 的结算结果（finalize 节点产出，CLI 与评估消费）。

    Attributes:
        run_id: Run 唯一 id（同时是 LangGraph thread_id）。
        status: RunStatus 字符串值。
        success: 测试是否通过（测试即奖励的唯一裁判）。
        steps / prompt_tokens / completion_tokens: 汇总用量。
        cost_usd: 用近似单价估算（仅相对比较，非账单）。
        duration_ms: Run 总耗时（毫秒）。
        final_output: 给人看的收尾文本（含终止原因）。
        patches: 补丁列表，每项 {"file": 路径, "diff": unified diff 文本}。
        usage_by_agent: 分角色 token/步数账单（multiagent 模式；单 Agent 为空）。
    """

    run_id: str
    status: str
    success: bool
    steps: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    duration_ms: int
    final_output: str = ""
    patches: list[dict[str, Any]] = field(default_factory=list)
    usage_by_agent: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 可存 dict（runs 表 result 字段用）。

        Args:
            无（仅读 self 字段）。

        Returns:
            全字段 dict；CLI --json 输出与 finish_run 落库都用它。
        """
        return {
            "run_id": self.run_id,
            "status": self.status,
            "success": self.success,
            "steps": self.steps,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
            "duration_ms": self.duration_ms,
            "final_output": self.final_output,
            "patches": self.patches,
            "usage_by_agent": self.usage_by_agent,
        }
