# CodeFix Agent — 开发规格（DEV_SPEC）

> 本文档是 CodeFix Agent 的**唯一权威开发规格**，供开发 Agent（AI 或人）据此独立实现。
> **本文档自包含**：把它单独放到任何地方，不依赖其它任何文件，即可从零完整复现本项目。
> 所有数据模型、SQL 建表、提示词、基准任务清单、配置默认值均已内嵌。
>
> 本文档不包含时间排期；一切以「模块契约 + 验收标准」驱动。

---

## 1. 项目定位

### 1.1 目标
构建一个**编码修复 Agent**：输入一个代码仓库路径 + 一条失败的测试命令（+ 可选 Issue 描述），
Agent 自主完成：

```
理解任务 → 定位缺陷 → 生成补丁 → 沙箱执行测试 → 反思/审查 → 重规划 → 直到测试通过或预算耗尽
```

支持**三种运行模式**（`--mode` 选择，决定图的形态）：

| 模式 | 图形态 | 用途 |
|---|---|---|
| `react` | diagnose → decide → … → reflect 纯 ReAct 循环 | 最小基线 |
| `plan_execute` | react + plan 节点 | 默认模式 |
| `multiagent` | Supervisor 派活给 Locator / Repairer / Critic 三个子图 | 多角色协作，评估对比用 |

### 1.2 核心价值主张
- **测试即奖励**：以测试命令的退出码/输出作为唯一客观反馈信号，驱动反思与重规划。
- **无 RAG**：代码上下文基于 traceback 栈帧 + AST/符号图 + repo map，禁止向量检索 / Embedding。
- **框架优先**：Agent 编排统一用 LangGraph（StateGraph + 条件边 + 子图 + Checkpointer +
  `interrupt`），不重复造轮子。
- **权限隔离的多角色协作**：子 Agent 之间不直接通信；每个角色只能看到「属于自己的工具子集」
  （从源头杜绝越权，而不是先给再拦）；下属只向 Supervisor 交**结构化报告**。
- **安全执行**：命令白/黑名单 + 路径沙箱 + 危险工具人工审批（HITL）+ 测试文件保护。
- **主用 DeepSeek**：LLM 默认走 DeepSeek 官方 API（OpenAI 兼容），provider 可切换。
- **可评估**：内置可复现基准与评估框架，四种模式（single_shot 基线 / react / plan_execute /
  multiagent）同台对比。
- **全程可回放**：事件粒度 JSONL trace，`replay` 可完整重建任何一次 Run。

### 1.3 非目标（明确排除，不得实现）
- ❌ 任何形式的 RAG / 向量数据库 / Embedding / 语义检索。
- ❌ 外部多 Agent 编排框架（AutoGen / CrewAI / Semantic Kernel / langgraph-supervisor）；
  多 Agent 用**手写 LangGraph 子图**实现，机制必须可见。
- ❌ 多语言支持（初始仅 Python 仓库）。
- ❌ 模型微调 / 训练；云部署 / 多租户。
- ❌ 多 Agent 之间的并行执行（Supervisor 模式本身是串行派活；并行是未来扩展点）。

---

## 2. 名词定义

| 名词 | 含义 |
|---|---|
| Run | 一次完整任务执行，唯一 `run_id`（同时是 LangGraph `thread_id`） |
| Step | Run 中的一步「思考 → 工具调用 → 观察」，落库展示与评估用 |
| Event | trace 中的原子事件（节点进出 / LLM 调用 / 工具执行 / 审批 / 报告），回放用 |
| Task | 待修复任务：仓库路径 + 测试命令（+ 可选描述） |
| Tool | Agent 可调用的原子能力（读文件、打补丁、跑测试等） |
| Observation | 工具执行返回给 Agent 的结果文本 |
| Trajectory | 一次 Run 的完整 Step 序列 |
| Guard | 预算/安全/审批判定的统称 |
| HITL | Human-in-the-Loop 人工审批 |
| Role | multiagent 模式下的角色：supervisor / locator / repairer / critic |
| Supervisor | 主管节点：无工具，只决定「派给谁 + 给什么指令」，收结构化报告，判终止 |
| AgentReport | 子 Agent 交回 Supervisor 的结构化报告（见 §7.3） |
| Hops | Supervisor 派活次数（防死循环的上限计数） |
| 内层步数 | 单个子 Agent 一次派活中允许的 decide 次数上限 |
| Benchmark | 用于评估的固定任务集 |

---

## 3. 技术栈与依赖

| 类别 | 选型 | 说明 |
|---|---|---|
| 语言 | Python **3.11+** | 使用 `X | None` 等新语法 |
| Agent 编排 | **LangGraph**（`langgraph>=0.2`）+ `langgraph-checkpoint-sqlite>=2.0` | StateGraph、条件边、子图、Checkpointer、`interrupt` |
| LLM 抽象 | **langchain-core**（`>=0.3`） | `BaseChatModel` / `BaseMessage` 抽象 |
| LLM 调用 | DeepSeek API（`langchain-openai>=0.2` 兼容模式），主用 `deepseek-chat` | provider 可切换 |
| HTTP | `httpx` | 兼容客户端与自定义 provider |
| 代码理解 | 标准库 `ast` | 禁止 embedding |
| 执行沙箱 | Docker（可选）/ 受限 subprocess（默认回退） | 见 §12 |
| 存储 | `sqlite3`（WAL）+ JSONL | RunStore / 事件 trace / Checkpointer 共用同一 DB 文件 |
| CLI | `typer` + `rich` | §8.13 |
| Dashboard | `streamlit` + `plotly` | §8.14 |
| MCP（可选） | `mcp>=1.0.0,<2.0.0` | 仅 client 侧，见 §8.2 |
| 配置 | `pyyaml` + `python-dotenv` | §9 |
| 测试 | `pytest` + `pytest-asyncio`；Lint：`ruff`（line-length=100） | §15 |

依赖约束：
- 不引入本表之外的运行时依赖；`mcp` 锁 `<2.0.0`；
- 业务代码统一走 `langchain-core` 抽象，不直接依赖某 provider 私有 API。

---

## 4. 系统架构

### 4.1 分层图

```
┌────────────────────────────────────────────────────────────────┐
│  交互层  CLI (typer+rich) · Streamlit Dashboard                  │
└────────────────────────────┬───────────────────────────────────┘
                             │ 只调用 AgentRunner + 读写 RunStore
┌────────────────────────────▼───────────────────────────────────┐
│  编排层  core/（单图）· core/agents/（multiagent 顶图+子图）      │
│          AgentRunner → 编译并 invoke 图                          │
└──┬──────────┬──────────┬──────────┬──────────┬─────────────────┘
   ▼          ▼          ▼          ▼          ▼
 ToolRegistry ContextManager  Memory   RunStore/TraceStore   Sandbox
 (原生+MCP)  (traceback/AST/ (Working/ (SQLite+JSONL事件)   (docker/
             符号图,无RAG)   Episodic)                        subprocess)
```

分层依赖约束（强制）：
- 交互层只调用 `AgentRunner` + 读写 `RunStore`，不得直接碰 `sandbox/`；
- 模块间只通过 `core/types.py` 的数据模型与公开接口交互；`context/` 不得依赖 `store/`。

### 4.2 三种模式的数据流

**`react` / `plan_execute`（单 Agent 模式）**：

```
START → diagnose → [plan] → decide
decide ─→ guard ─┬→ approval → execute → record
                 ├→ execute ─────────→ record
                 └→ record（DENY，写错误观察）
record ─┬→ finalize → END（finish 被调用或测试通过）
        └→ reflect ─┬→ plan（should_replan 且预算未耗尽）
                    ├→ decide
                    └→ finalize（预算耗尽优先于重规划）
react 模式跳过 plan；plan_execute 全图。
```

**`multiagent`（顶层图）**：

```
START → diagnose → supervisor
supervisor ─┬→ locator（子图）──→ supervisor
            ├→ repairer（子图）→ supervisor
            ├→ critic（子图）──→ supervisor
            └→ finalize ──────→ END
终止条件：supervisor 决策 FINISH ｜ hops ≥ MAX_HOPS ｜ 全局预算耗尽
```

子 Agent 的内层循环（每个角色子图内部，结构相同、工具集不同）：

```
START → decide → guard ─┬→ approval → execute → record → route
                        ├→ execute ─────────→ record → route
                        └→ record（DENY）────────────→ route
route：内层步数耗尽 或 子 Agent 认为完成 → report → END
       否则 → decide
report 节点：把内层轨迹蒸馏为一份 AgentReport 返回父图
```

### 4.3 multiagent 的五条结构约束（定义特征，缺一不可）
1. **下属之间不直接通信**：locator 干完回 supervisor，不直连 repairer；
2. **只有 supervisor 决定流程**：子 Agent 不决定下一步派给谁；
3. **权限隔离靠「不给工具」**：按角色过滤工具 schema 列表，locator 从源头拿不到 `write_file`；
4. **信息由主管裁剪**：子 Agent 只看 supervisor 写进 `instruction` 的蒸馏信息，不看全量历史；
5. **预算是全局仲裁者**：跨子图汇总用量，任一预算维度耗尽立即 finalize。

---

## 5. 节点命名规范（强制）

### 5.1 单 Agent 模式节点

| 节点 | 职责（一句话） | 命名说明 |
|---|---|---|
| `diagnose` | 初诊：先跑一次失败测试 → 解析 traceback 栈帧 → 构建无 RAG 上下文 | 名字强调「先拿失败现场再干活」 |
| `plan` | 规划：调 LLM 生成 Plan | — |
| `decide` | 决策：调 LLM 选择工具与参数，产出待执行调用，**不执行** | 与「执行」严格分开：本节点只做选择 |
| `guard` | 审查：预算→路径→命令→审批四级校验 | — |
| `approval` | 审批：危险工具 `interrupt()` 挂起等人工决策 | — |
| `execute` | 执行：真正调用工具（经沙箱） | 与 `decide` 成对：决策在先，执行在后 |
| `record` | 落库：把本步观察写入 RunStore/JSONL，清理本轮状态 | 名字如实反映「存档」职责 |
| `reflect` | 反思：分析观察，决定 replan/继续/收尾 | — |
| `finalize` | 结算：算 RunResult 落库 | — |

### 5.2 multiagent 模式节点

| 节点 | 是否调 LLM | 职责 |
|---|---|---|
| `supervisor` | ✅ 每次派活 1 次 | 看任务 + 历史报告 + hops → 输出受限 JSON `{next_agent, instruction}` |
| `locator` | 内层最多 6 次 | 只读探索：读文件/搜索/跑测试取证 → 交「诊断报告」 |
| `repairer` | 内层最多 8 次 | 修代码：apply_patch/write_file（经审批）→ 跑测试 → 交「修复报告」 |
| `critic` | 最多 2 次 | 审查 diff：是否对根因、是否碰测试文件、是否最小改动 → 交「审查裁决」 |
| `report` | ✅ 1 次 | 子图收尾：把内层轨迹蒸馏为 AgentReport（三个角色子图共用结构） |

### 5.3 `Step.state` 字段的语义约定（写进代码 docstring）
`steps` 表与 `Step.state` 的值 = **写入该轨迹步的图节点名**，它既是节点名也是轨迹类别，
取值即 §5.1 / §5.2 的节点名集合。CLI 与 Dashboard 的实时展示在节点名旁附一句中文职责说明
（如 `record` →「落库：记录本步观察」），防止裸名字被误读。

---

## 6. 目录结构（强制）

```
codefix-agent/
├── pyproject.toml                # 元数据+依赖；entry point: codefix = codefix.cli.main:app
├── DEV_SPEC.md                   # 本文档（唯一权威规格）
├── .env.example                  # 密钥模板
├── config/
│   ├── settings.yaml             # §9 全文
│   └── prompts/                  # §10 全文；缺失时回退内置规则策略
│       ├── planner.txt executor.txt reflector.txt compact.txt
│       └── supervisor.txt locator.txt repairer.txt critic.txt
├── src/codefix/
│   ├── core/                     # 领域模型 + 单图编排
│   │   ├── types.py              # §7 全部数据模型（唯一跨模块契约）
│   │   ├── state.py              # AgentState + initial_state
│   │   ├── settings.py           # 配置加载/校验/路径解析/Key 解析/提示词加载
│   │   ├── graph.py              # build_graph / compile_graph（react|plan_execute）
│   │   ├── nodes.py              # diagnose/plan/decide/guard/approval/execute/record/
│   │   │                         #   reflect/finalize 节点实现 + 路由函数
│   │   ├── runner.py             # AgentRunner：组装依赖、invoke、interrupt 处理、落库
│   │   ├── planner.py / reflector.py / guard.py
│   │   └── agents/               # ── multiagent 编排 ──
│   │       ├── __init__.py       # build_multi_graph 入口
│   │       ├── roles.py          # 角色定义 + 角色工具矩阵 + build_role_registry
│   │       ├── reports.py        # AgentReport 模型 + 各角色 report 的蒸馏/校验
│   │       ├── subagent.py       # build_agent_subgraph(role)：内层循环子图工厂
│   │       └── supervisor.py     # supervisor 节点 + 受限 JSON 解析 + FINISH 回退
│   ├── llm/                      # base_llm(协议) / langchain_llm(主) / openai_llm(回退) / llm_factory
│   ├── tools/
│   │   ├── base_tool.py registry.py mcp_adapter.py（可选）
│   │   └── native/               # read_file write_file apply_patch list_dir search_code
│   │                             #   run_command run_tests git_tools finish
│   ├── context/                  # traceback_parser repo_map symbol_graph manager
│   ├── memory/                   # working episodic compressor
│   ├── store/                    # run_store checkpointer schema.sql（§8.11）
│   ├── hitl/approval.py          # ApprovalGate 三实现 + interrupt 桥接
│   ├── sandbox/                  # base docker_sandbox subprocess_sandbox + create_sandbox 工厂
│   ├── observability/logger.py   # 结构化日志（stderr）
│   ├── cli/main.py               # typer：run / runs / eval / mcp
│   └── dashboard/app.py          # streamlit 六页
├── eval/                         # harness metrics report benchmarks/（§11）
├── tests/                        # unit / integration / e2e / fixtures（§15）
└── data/                         # 运行时产物（gitignore）：runs.db traces/
```

---

## 7. 数据模型（`core/types.py`，全部 `@dataclass`，中文 docstring）

> 以下模型是**唯一跨模块通信契约**。仅依赖标准库（dataclasses/enum/typing/uuid），
> 不得依赖 LangGraph / LangChain / 任何 provider。

### 7.1 枚举

```python
class RunStatus(StrEnum):
    DONE = "DONE"; FAILED = "FAILED"; TIMEOUT = "TIMEOUT"; BUDGET_EXCEEDED = "BUDGET_EXCEEDED"

class AgentMode(StrEnum):
    REACT = "react"; PLAN_EXECUTE = "plan_execute"; MULTIAGENT = "multiagent"

class ApprovalMode(StrEnum):
    AUTO = "auto"; MANUAL = "manual"

class GuardAction(StrEnum):
    ALLOW = "ALLOW"; DENY = "DENY"; NEED_APPROVAL = "NEED_APPROVAL"

class ApprovalStatus(StrEnum):
    PENDING = "PENDING"; APPROVED = "APPROVED"; REJECTED = "REJECTED"

class CheckpointerKind(StrEnum):
    SQLITE = "sqlite"; MEMORY = "memory"; NONE = "none"

class Role(StrEnum):
    SUPERVISOR = "supervisor"; LOCATOR = "locator"; REPAIRER = "repairer"; CRITIC = "critic"

def new_id(prefix: str = "") -> str:
    """生成 12 位十六进制随机 id，可选前缀（形如 run-xxxxxxxxxxxx）。"""
```

### 7.2 基础模型

```python
@dataclass
class Message:        # role: system|user|assistant|tool; content; tool_call_id; name
@dataclass
class ToolCall:       # id; name; arguments: dict
@dataclass
class ChatResponse:   # content; tool_calls; model; usage; raw
                     # property: prompt_tokens / completion_tokens / total_tokens
@dataclass
class ToolResult:     # ok; output(已截断); error; meta
                     # to_observation(): 失败时返回 "[ERROR] {error}"
@dataclass
class Task:           # repo_path; test_command; description=""; task_id=""
                     # to_prompt(): 渲染为提示词中的任务信息文本块
@dataclass
class Plan:           # steps: list[str]; rationale
                     # to_text(): 渲染编号计划文本
@dataclass
class Reflection:     # analysis; next_action; should_replan=False
@dataclass
class Usage:          # steps; prompt_tokens; completion_tokens; started_at; elapsed_ms
                     # property total_tokens; to_dict()
@dataclass
class GuardDecision:  # action: GuardAction; reason
                     # property allowed / denied / needs_approval
@dataclass
class ContextBundle:  # files: dict[path,content]; repo_map; traceback_targets; notes
                     # to_prompt(max_chars=60000) / changed_hint
@dataclass
class ApprovalRequest:  # run_id; step_idx; tool; args
```

### 7.3 `Step` 与 `AgentReport`

```python
@dataclass
class Step:
    """轨迹中的一步。state = 写入该步的图节点名（§5.3 语义约定）。"""
    idx: int
    state: str                    # diagnose/plan/decide/guard/approval/execute/record/
                                  #   reflect/finalize/supervisor/report
    agent: str = ""               # multiagent 模式下产出该步的角色名；单 Agent 模式为空
    thought: str = ""             # 该步的思考/理由
    tool: str = ""               # 调用的工具名（非工具步为空）
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    elapsed_ms: int = 0
    tokens: int = 0


@dataclass
class AgentReport:
    """子 Agent 交回 Supervisor 的结构化报告（multiagent 模式的通信契约）。

    子 Agent 之间的信息只通过本结构传递；Supervisor 决定把哪些内容蒸馏进
    下一次派活的 instruction（信息由主管裁剪，见 §4.3 第 4 条）。
    """
    agent: str                    # 产出角色：locator | repairer | critic
    status: str                   # ok | failed
    summary: str                  # 给主管和下一个 Agent 看的一段话
    data: dict[str, Any] = field(default_factory=dict)   # 机器可读键值（见下）
    evidence: str = ""            # 依据（引用了哪些文件/输出），防幻觉

# 各角色 data 字段的必含键（report 节点负责填充，reports.py 负责校验）：
# locator.data  = {"suspect_files": [...], "root_cause": "...", "traceback_targets": [...]}
# repairer.data = {"patched_files": [...], "test_passed": bool, "test_output_tail": "..."}
# critic.data   = {"verdict": "approve" | "reject", "reasons": [...],
#                  "touched_test_files": bool}
```

### 7.4 `RunResult`

```python
@dataclass
class RunResult:
    run_id: str; status: str; success: bool
    steps: int; prompt_tokens: int; completion_tokens: int
    cost_usd: float; duration_ms: int
    final_output: str = ""
    patches: list[dict[str, Any]] = field(default_factory=list)   # 每项 {file, diff}
    usage_by_agent: dict[str, dict[str, int]] = field(default_factory=dict)  # 分角色账单
```

### 7.5 图状态（`core/state.py`）

```python
class AgentState(TypedDict, total=False):
    """LangGraph StateGraph 全局状态（顶层图，三种模式共用）。"""
    task: Task
    run_id: str
    mode: str                                    # react | plan_execute | multiagent
    context: ContextBundle
    plan: Plan
    messages: Annotated[list[Message], add]      # add 归约器：追加合并
    steps: Annotated[list[Step], add]
    pending_tool_calls: list[ToolCall]
    current_tool_call: ToolCall | None            # 本轮待执行（单 Agent 模式：decide 产出）
    guard_decision: GuardDecision | None
    approval_decision: bool
    last_observation: str
    last_test_ok: bool
    reflection: Reflection | None
    usage: Usage                                 # 全局预算账（multiagent 下跨子图汇总）
    usage_by_agent: dict[str, Usage]              # 分角色账（收尾并入 RunResult）
    step_idx: int
    done: bool; status: str; final_output: str
    patches: Annotated[list[dict], add]
    error: str
    # ── multiagent 模式字段 ──
    reports: Annotated[list[AgentReport], add]   # 各子 Agent 的结构化报告（追加合并）
    next_agent: str                              # supervisor 决策：locator|repairer|critic|FINISH
    instruction: str                             # supervisor 给下一个子 Agent 的指令
    hops: int                                    # supervisor 已派活次数
    _last_elapsed_ms: int
    _result: object


class AgentInnerState(TypedDict, total=False):
    """子 Agent 子图的内部状态。

    父图派活时由 supervisor 节点从 AgentState 构造；子图 END 后由
    「report 节点产出的增量」映射回父状态（reports / usage_by_agent / last_test_ok）。
    """
    task: Task
    role: str                                    # 当前角色
    instruction: str                             # supervisor 蒸馏后的指令
    context: ContextBundle                       # 与父图共享同一份初诊上下文
    distilled: str                               # supervisor 提供的历史摘要（不是全量历史）
    run_id: str; step_idx: int                   # 落库共用父 Run 的 id 与步号序列
    inner_steps: int                             # 已消耗的 decide 次数
    inner_budget: int                            # 上限（来自 §9 agents.inner_steps[role]）
    messages: Annotated[list[Message], add]
    current_tool_call: ToolCall | None
    guard_decision: GuardDecision | None
    approval_decision: bool
    last_observation: str
    last_test_ok: bool
    usage: Usage                                 # 本子图内累计（收尾时并入父 usage_by_agent）
    report: AgentReport | None                   # report 节点产出
```

---

## 8. 接口契约（必须按签名实现）

### 8.1 LLM 客户端（`llm/`）

```python
class BaseLLM(Protocol):
    def chat(self, messages: list[Message], tools: list[dict] | None = None,
             **kwargs: Any) -> ChatResponse: ...
    def as_langchain_model(self) -> BaseChatModel: ...

class LLMFactory:
    @classmethod
    def register_provider(cls, name: str, provider_cls: type) -> None: ...
    @classmethod
    def create(cls, settings: Settings) -> BaseLLM: ...          # 读 settings.llm.provider
    @classmethod
    def list_providers(cls) -> list[str]: ...
```

- 主用 `deepseek`：基于 `ChatOpenAI(base_url="https://api.deepseek.com")`，默认模型 `deepseek-chat`
  （可切 `deepseek-reasoner`）；兼容 `openai` 及其它 OpenAI 兼容端点（同一实现 + 不同 base_url）。
- `openai_llm.py` 保留原生 SDK 回退实现（`langchain-openai` 不可用时启用）。
- API Key 解析顺序：显式参数 > `settings.llm.api_key` > 环境变量（`DEEPSEEK_API_KEY` / `OPENAI_API_KEY`）。
- 工具调用解析必须正确回填 `tool_call_id`；失败抛 `LLMCallError`，不得静默吞错。

### 8.2 Tool 抽象、注册表与角色注册表（`tools/` + `core/agents/roles.py`）

```python
class Tool(ABC):
    name: str; description: str; input_schema: dict; requires_approval: bool = False
    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult: ...

class ToolRegistry:
    def register(self, tool: Tool, *, namespace: str | None = None) -> None: ...
    def get(self, name: str) -> Tool: ...
    def schemas(self) -> list[dict]: ...          # 供 LLM 的 tools 参数
    def schemas_for(self, names: list[str]) -> list[dict]: ...   # 按角色过滤
    def execute(self, name: str, args: dict) -> ToolResult: ... # 捕获一切异常转 ToolResult(ok=False)
    def requires_approval(self, name: str) -> bool: ...
    def list_names(self) -> list[str]: ...

# tools/__init__.py
def build_registry(*, repo_root, sandbox, settings, test_command) -> ToolRegistry: ...
```

**角色工具矩阵与角色注册表（`core/agents/roles.py`）——权限隔离的实现**

```python
ROLE_TOOLS: dict[str, list[str]] = {
    "supervisor": [],                      # 主管无工具：想干活必须派人（层级强制体现）
    "locator":   ["read_file", "list_dir", "search_code",
                  "git_status", "git_diff", "run_tests"],
    "repairer":  ["read_file", "search_code", "apply_patch", "write_file",
                  "run_tests", "git_diff", "git_restore", "run_command"],
    "critic":    ["read_file", "git_diff", "git_status", "search_code"],
}

def build_role_registry(*, base: ToolRegistry, role: str) -> ToolRegistry:
    """按角色构造只含该角色工具的注册表视图。

    不做运行时权限检查，而是按角色构造不同的工具 schema 列表：
    locator 根本不知道 write_file 的存在——从源头杜绝越权，比「先给再拦」干净。
    """
```

- 工具注册名冲突时用命名空间 `f"{namespace}.{tool.name}"`；每个原生 Tool 提供
  `to_langchain_tool()` 适配，但**执行仍统一走 ToolRegistry.execute**（保证 Guard+审批+沙箱约束）。
- `run_tests` 与 `run_command` 必须经沙箱层，不得 `subprocess.run` 裸跑；
  所有输出按 `agent.max_output_chars` 截断。
- MCP（可选）：`MCPToolAdapter` + `MCPClientManager`（`connect_all` / `register_into` / `close`），
  工具命名空间 `{server}.{tool}`，同样必须经 Guard + 审批 + 超时 + 截断；默认 `mcp.enabled: false`，
  关闭时不得影响主流程。

### 8.3 原生工具（`tools/native/`）

| 工具 | 参数 | requires_approval | 说明 |
|---|---|---|---|
| `read_file` | path, start_line?, end_line? | 否 | 读文件（行号范围可选），输出截断 |
| `list_dir` | path, depth? | 否 | 列目录树 |
| `search_code` | pattern, glob?, regex?, max_results? | 否 | 正则/子串代码搜索（禁止 embedding） |
| `write_file` | path, content | **是** | 整文件写入，生成 diff；受 §8.8 测试文件保护约束 |
| `apply_patch` | path, diff | **是** | 应用 unified diff（自足 diff 应用器，优先于整文件重写）；受测试文件保护约束 |
| `run_command` | command, timeout? | **是** | 沙箱执行任意命令（白/黑名单约束） |
| `run_tests` | command?, timeout? | 否 | 沙箱跑测试；meta 含 `test_ok`（exit_code==0） |
| `git_status` / `git_diff` | path? | 否 | 查看仓库状态/差异 |
| `git_restore` | path | **是** | 回滚文件改动 |
| `finish` | summary | 否 | Agent 主动结束任务（单 Agent 模式） |

### 8.4 ContextManager（`context/`，**无 RAG**）

```python
class ContextManager:
    def __init__(self, settings, test_runner: Callable[[str], str]) -> None: ...
    def build_context(self, task: Task, repo_root: str) -> ContextBundle: ...
    def compact(self, history: list[Step], max_chars: int) -> str: ...
    def expand_working_set(self, bundle, changed_files: list[str]) -> ContextBundle: ...
```

1. **traceback_parser**：从最近一次测试输出解析失败栈帧 → `traceback_targets`（第一优先信号）；
2. **repo_map**：`ast` 生成每个 `.py` 的类/函数签名大纲；
3. **symbol_graph**：解析 import/定义/引用，从目标文件向外扩展 `working_set_expand_hops` 跳；
4. **预算裁剪**：优先级 traceback 目标 → 已改动文件 → 其依赖，按 `max_context_tokens` 裁剪；
5. 禁止任何 embedding / 向量相似度 / 语义检索。
6. `test_runner` 由 Runner 注入（内部经 `registry.execute("run_tests", ...)` 走沙箱）——
   `diagnose` 节点正是靠它先跑一次失败测试。

### 8.5 Memory（`memory/`）

```python
@dataclass
class WorkingMemory:        # plan; working_set: set[str]; last_test_output; failure_history
class EpisodicMemory:       # SQLite；add_run / similar_past_runs（结构化匹配，禁向量检索）
class ContextCompressor:    # 调 LLM 生成摘要（prompt §10.4），替代塞全量历史
```

> 实现说明：EpisodicMemory 允许实现但**不要求接入主流程**；若接入，必须修订本规格
> （写明注入点与检索时机）——避免「写了没用上」的模块歧义。

### 8.6 单 Agent 图与运行器（`core/graph.py` + `core/nodes.py` + `core/runner.py`）

```python
NODE_DIAGNOSE = "diagnose"; NODE_PLAN = "plan"; NODE_DECIDE = "decide"
NODE_GUARD = "guard"; NODE_APPROVAL = "approval"; NODE_EXECUTE = "execute"
NODE_RECORD = "record"; NODE_REFLECT = "reflect"; NODE_FINALIZE = "finalize"

def build_graph(deps: GraphDeps) -> StateGraph: ...       # §4.2 单图结构
def compile_graph(deps: GraphDeps, checkpointer=None) -> CompiledStateGraph: ...
```

节点语义（`GraphDeps` 持有全部依赖，由 `AgentRunner.create` 组装注入）：

| 节点 | 行为 | 返回增量 |
|---|---|---|
| `diagnose` | 初始化预算计时；调 ContextManager.build_context（内含先跑一次失败测试） | context, usage |
| `plan` | Planner.plan → Step(state="plan") 落库 | plan, step_idx+1 |
| `decide` | LLM.chat(registry.schemas()) 选工具；**只取第一个调用**，多余的记日志忽略；LLMCallError → 错误观察不中断 Run | current_tool_call, usage(累加) |
| `guard` | Guard.check(tool, args, usage) | guard_decision；DENY 时写 `[ERROR]` 观察 |
| `approval` | 有 Checkpointer：`interrupt(payload)` 挂起；无：同步问 ApprovalGate | approval_decision；拒绝写 `[ERROR]` 观察 |
| `execute` | registry.execute → to_observation；test_ok/finish/file+diff 落状态与 patches | last_observation, last_test_ok, done, patches |
| `record` | 写 RunStore.append_step + trace 事件；**预算检查优先于重规划**（防 plan→guard(DENY) 死循环） | steps, step_idx+1, 清 current_tool_call |
| `reflect` | Reflector.reflect | reflection, step_idx+1 |
| `finalize` | 算 RunResult（estimate_cost 用近似单价，仅相对比较）落库 | done, status, _result |

条件边：
1. `diagnose → plan`（plan_execute）｜`diagnose → decide`（react）；
2. `decide → guard`（有调用）｜`decide → reflect`（无调用）；
3. `guard → approval`（NEED_APPROVAL）｜`guard → execute`（ALLOW）｜`guard → record`（DENY）；
4. `approval → execute`（批准）｜`approval → record`（拒绝）；
5. `execute → record`；
6. `record → finalize`（done 或 last_test_ok）｜`record → reflect`；
7. `reflect → plan`（should_replan）｜`reflect → decide`｜`reflect → finalize`（预算耗尽优先）。

```python
class AgentRunner:
    def __init__(self, settings, graph, store, approval, guard, *, deps=None,
                 checkpointer=None) -> None: ...
    @classmethod
    def create(cls, settings, *, mode=None, approval_gate=None, llm=None,
               mcp_manager=None) -> AgentRunner: ...
    def run(self, task: Task, *, on_update=None) -> RunResult: ...
    async def arun(self, task: Task) -> RunResult: ...
```

Runner 职责边界：**只**做「按任务重建 registry/sandbox（`_prepare_for_task`）→ create_run →
invoke/stream → 捕获 `__interrupt__` 交 ApprovalGate 决策 → `Command(resume=...)` → 提取
`_result` 落库」，不内联业务逻辑。multiagent 模式下 `run` 结构完全相同，只是编译的图换成
`build_multi_graph`。

### 8.7 Planner / Reflector（`core/`）

```python
class Planner:
    def plan(self, task: Task, context: ContextBundle) -> Plan: ...
class Reflector:
    def reflect(self, task: Task, history: list[Step], observation: str) -> Reflection: ...
```

提示词来自 `config/prompts/*.txt`（占位符替换）；输出必须是结构化 JSON；
**解析失败重试一次，再失败回退内置规则策略**（回退策略见 §10.6），不中断 Run。

### 8.8 Guard / 预算 / 测试文件保护（`core/guard.py`）

```python
class Guard:
    def __init__(self, settings: Settings, repo_root: str | Path,
                 registry: ToolRegistry | None = None) -> None: ...
    def check(self, tool_name: str, args: dict, usage: Usage) -> GuardDecision: ...
    def record(self, usage: Usage, tokens: int, *, steps: int = 1) -> Usage: ...
    def is_exhausted(self, usage: Usage) -> tuple[bool, str]: ...
```

校验顺序（任一 DENY 即终止后续检查）：
1. **预算**：`steps ≥ agent.max_steps`（默认 20）｜`total_tokens ≥ agent.max_tokens`（200k）｜
   墙钟 ≥ `agent.timeout_seconds`（900s）→ DENY「预算耗尽」；
2. **路径沙箱**（`_PATH_TOOLS`：read_file/write_file/apply_patch/list_dir/git_restore/git_status/git_diff）
   ：路径 `resolve()` 后必须等于仓库根或在其内，禁止 `../` 穿越 → DENY；
3. **测试文件保护**：写类工具（`write_file`/`apply_patch`/`git_restore`）的目标路径
   命中测试文件模式 → 按 `guard.test_file_policy` 决策：
   - `protect`（默认）：`manual` 模式 → **NEED_APPROVAL**（人工确认是否真的要改测试）；
     `auto` 模式 → **DENY**（写错误观察让 Agent 反思改用别的方案）；
   - `allow`：跳过本检查；
   - 测试文件模式：文件名匹配 `test_*.py` / `*_test.py` / `conftest.py`，
     或路径位于 `tests/` 目录（相对仓库根）。
4. **命令白/黑名单**（`_COMMAND_TOOLS`：run_command/run_tests）：先黑名单**子串匹配**
   （`rm -rf`/`curl`/`wget`/`ssh`/`sudo`）→ DENY；再取命令头（剥路径与 `.exe`）对白名单
   精确匹配，白名单外 → DENY；
5. **审批判定**：工具在 `graph.interrupt_on`（默认
   `["write_file","apply_patch","run_command","git_restore"]`）或
   `registry.requires_approval` 为真 → NEED_APPROVAL；否则 ALLOW。

### 8.9 HITL 审批（`hitl/approval.py`）

```python
class ApprovalGate(ABC):
    @abstractmethod
    def request(self, req: ApprovalRequest) -> bool: ...   # True=批准

class AutoApproveGate(ApprovalGate): ...    # --approve auto
class CLIPromptGate(ApprovalGate): ...       # 终端 [y/N]；EOF/中断默认拒绝
class StoreGate(ApprovalGate): ...           # 写 approvals 表轮询（供 Streamlit）

class LangGraphApprovalAdapter:
    def build_interrupt_payload(self, req) -> dict: ...
    def parse_resume(self, value) -> bool: ...
```

- 审批结果必须落库（`approvals` 表），CLI 与 Streamlit 共用同一状态。
- 与 LangGraph 集成：`approval` 节点内 `interrupt({...})` 挂起；AgentRunner 捕获
  `__interrupt__` → ApprovalGate 决策 → `Command(resume=approved)`。
  **子图内的 interrupt 同样有效**（thread_id=run_id 的 Checkpointer 覆盖子图挂起恢复）。

### 8.10 多 Agent 编排（`core/agents/`）★

#### 8.10.1 supervisor 节点

```python
def make_supervisor_node(deps: GraphDeps) -> Callable[[AgentState], dict]:
    """构造 supervisor 节点函数。"""
# 行为：
# 1. 预算优先：Guard.is_exhausted(usage) → 直接 next_agent="FINISH"（不问 LLM）；
# 2. 组 prompt：任务 + 全部 reports（每份渲染为「角色/状态/摘要/data/evidence」）
#    + hops + 各角色剩余预算 → LLM（tools=None，纯文本决策）；
# 3. 解析受限 JSON：{"next_agent": "locator|repairer|critic|FINISH", "instruction": "..."}；
# 4. 解析失败 → 回退 FINISH（保守收尾，不硬编、不重试到死）；
# 5. instruction 必须自包含：把给下一个角色需要的关键信息（诊断结论/审查意见/测试状态）
#    蒸馏进去——子 Agent 看不到 reports 全量，只看 instruction + 初诊 context；
# 6. 返回增量：{next_agent, instruction, hops: hops+1, agent: "supervisor"}。
```

supervisor 顶层路由：

```python
def route_after_supervisor(state) -> str:
    """FINISH / hops≥MAX_HOPS(6) / 预算耗尽 → finalize；否则按 next_agent 进入对应子图。"""
```

#### 8.10.2 子 Agent 子图工厂（`core/agents/subagent.py`）

```python
def build_agent_subgraph(deps: GraphDeps, role: str) -> CompiledStateGraph:
    """按角色构造一个内层循环子图（locator / repairer / critic 共用同一结构）。

    结构：START → decide → guard ─┬→ approval → execute → record → route_inner
                                    ├→ execute ─────────→ record → route_inner
                                    └→ record(DENY) ───────────→ route_inner
            route_inner：inner_steps ≥ inner_budget 或 Agent 报告完成 → report → END
                          否则 → decide
    参数化差异（全部来自 §9 配置与 §8.2 角色矩阵）：
      - registry：build_role_registry(base, role)——角色只能看到自己的工具；
      - inner_budget：agents.inner_steps[role]；
      - decide 的 prompt：config/prompts/<role>.txt + instruction + distilled + context；
      - report 的 prompt：§10.5 报告契约。
    """
```

- 子图节点复用 §8.6 的 decide/guard/approval/execute/record 实现（对 `AgentInnerState` 操作）；
- 子图内的 LLM 用量累入 `AgentInnerState.usage`；report 节点收尾时：
  a) 产 `AgentReport`；b) 返回父图增量：`reports=[report]`、
  `usage_by_agent[role] += inner_usage`、全局 `usage` 同步累加、
  repairer 时更新父 `last_test_ok`。

#### 8.10.3 顶层 multi 图（`core/agents/__init__.py`）

```python
def build_multi_graph(deps: GraphDeps) -> StateGraph:
    """START → diagnose → supervisor；supervisor 条件边 → locator|repairer|critic|finalize；
    三个子图各自 add_edge 回 supervisor；finalize → END。"""
```

#### 8.10.4 成功判定与防死循环

| 机制 | 值/规则 | 说明 |
|---|---|---|
| `MAX_HOPS` | 6 | supervisor 派活次数上限，超过直接 finalize（终止原因写进 final_output） |
| 内层步数 | locator 6 / repairer 8 / critic 2 | 单次派活中 decide 次数上限 |
| supervisor 解析失败 | 回退 FINISH | 不猜、不重试到死 |
| 成功判定 | `last_test_ok=True` **且** 最近一次 critic `verdict=="approve"` | 测试仍是最高裁判；critic 只有一票否决权（打回则 supervisor 继续派活），没有通过权 |
| 全局预算 | 步数/token/墙钟任一耗尽 → finalize | 预算优先于一切决策 |

#### 8.10.5 状态映射（父 ↔ 子）

派活（supervisor → 子图）：从 AgentState 构造 AgentInnerState
{task, role, instruction, context（共享初诊）, distilled（supervisor 蒸馏）, run_id, step_idx,
inner_budget, usage=Usage()}。
收活（子图 report → 父）：reports 追加、usage_by_agent 合并、last_test_ok 更新（仅 repairer）、
step_idx 延续（子图内 record 已落库，父图步号序列连续）。

### 8.11 RunStore / TraceStore / 事件 trace（`store/`）

SQLite（WAL），`schema.sql`：

```sql
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, repo TEXT, task TEXT, mode TEXT,
  status TEXT, success INTEGER, steps INTEGER,
  prompt_tokens INTEGER, completion_tokens INTEGER, cost_usd REAL,
  duration_ms INTEGER, result TEXT,
  created_at TEXT, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS steps (
  run_id TEXT, idx INTEGER, state TEXT, agent TEXT DEFAULT '',
  thought TEXT, tool TEXT, args TEXT, observation TEXT, ok INTEGER,
  elapsed_ms INTEGER, tokens INTEGER, created_at TEXT,
  PRIMARY KEY (run_id, idx)
);
CREATE TABLE IF NOT EXISTS patches (
  run_id TEXT, idx INTEGER, file TEXT, diff TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS approvals (
  run_id TEXT, idx INTEGER, tool TEXT, args TEXT,
  status TEXT, decided_by TEXT, created_at TEXT, decided_at TEXT,
  PRIMARY KEY (run_id, idx)
);
```

接口：

```python
class RunStore:
    def create_run(self, task: Task, mode: str) -> str: ...
    def append_step(self, run_id: str, step: Step) -> None: ...      # 同时写一条 tool_result 事件
    def save_patch(self, run_id: str, idx: int, file: str, diff: str) -> None: ...
    def finish_run(self, run_id: str, result: RunResult) -> None: ...
    def list_runs(self, limit=50) -> list[dict]: ...
    def get_run(self, run_id: str) -> dict: ...
    def get_steps(self, run_id: str) -> list[dict]: ...
    def get_patches(self, run_id: str) -> list[dict]: ...
    def create_approval(self, req: ApprovalRequest) -> None: ...
    def resolve_approval(self, run_id: str, idx: int, approved: bool, by: str) -> None: ...
    def get_pending_approvals(self) -> list[dict]: ...

class TraceStore:
    """事件粒度 JSONL：data/traces/{run_id}.events.jsonl，每行一个事件（§13 格式）。"""
    def emit(self, run_id: str, event: str, data: dict, *, agent: str = "") -> None: ...
    def replay(self, run_id: str) -> list[Step]: ...   # 从事件流重建 Step 序列（只读）
```

- `steps` 表 = 人读摘要行；`.events.jsonl` = 回放源。`codefix runs replay` 读事件流重建；
  事件文件缺失时降级回退读 `steps` 表。
- LangGraph Checkpointer 与 RunStore 共用同一 SQLite 文件，`thread_id = run_id`；
  `store/checkpointer.py` 装配 `SqliteSaver`（`sqlite`）/`InMemorySaver`（`memory`）/None。

### 8.12 Eval Harness（`eval/`）

```python
class EvalHarness:
    # bench 每行一个 Task JSON（§11.1）；mode: react|plan_execute|multiagent
    def run(self, benchmark_path: str, *, mode: str | None = None,
            baseline: str | None = None) -> EvalReport: ...
    # baseline=single_shot：无 Agent 循环，任务直接丢给 LLM 一次（对比基线）

@dataclass
class EvalReport:
    total: int; passed: int; pass_at_1: float
    avg_steps: float; avg_tokens: float; avg_cost_usd: float; avg_duration_ms: float
    tool_call_valid_rate: float; approval_rate: float
    failures: list[dict]        # 失败分类：no_progress/budget_exceeded/wrong_file/
                                #   test_still_failing/tool_error
    mode: str = ""; baseline: dict | None = None   # 模式名与基线对比块
    def to_dict() -> dict; def to_markdown() -> str
```

报告必须包含**四模式对比表**：`single_shot` vs `react` vs `plan_execute` vs `multiagent`
（pass@1 / avg_steps / avg_tokens / avg_cost_usd / avg_duration_ms）。

### 8.13 CLI（`cli/main.py`，typer）

```
codefix run --repo PATH --test "CMD" [--desc TEXT] [--mode react|plan_execute|multiagent]
            [--max-steps N] [--approve auto|manual] [--config PATH] [--json]
codefix runs list [--limit N]
codefix runs show RUN_ID
codefix runs replay RUN_ID
codefix eval --bench PATH [--mode M] [--baseline single_shot] [--report out.json]
codefix mcp list
```

- 实时输出：rich 分步展示 `Thought / Action(tool+args) / Observation`；multiagent 模式额外展示
  `[Supervisor] hops=N → 派给 <role>` 与每份 AgentReport 摘要；补丁 diff 语法高亮。
- 退出码：`0` 成功 / `1` 任务失败 / `2` 配置错误。

### 8.14 Streamlit Dashboard（`dashboard/app.py`，6 页）

| 页面 | 数据来源 | 功能 |
|---|---|---|
| Runs | runs 表 | 列表（状态/步数/耗时/成本/模式） |
| Run Detail | steps 表 + events.jsonl | 轨迹时间线；按 agent 角色着色分组；逐步展开 |
| Diff | patches 表 | 补丁 diff 语法高亮 |
| Approvals | approvals 表 | 待审批列表 + 通过/拒绝（写回 DB） |
| Evaluation | EvalReport | pass@1 / 步数 / 成本 / 四模式对比（plotly） |
| Overview | 配置 + 汇总 | 模型 / 工具集 / 模式 / 预算 / 角色矩阵 |

约束：Dashboard 不得内联 Agent 业务逻辑；运行任务用 subprocess 启动 `codefix run`；
只读 + 审批写回。

---

## 9. 配置规格（`config/settings.yaml` 全文）

```yaml
llm:
  provider: "deepseek"          # deepseek（默认）| openai | openai_native
  model: "deepseek-chat"        # 可选 deepseek-reasoner
  base_url: "https://api.deepseek.com"
  api_key: ""                   # 留空 → 读环境变量 DEEPSEEK_API_KEY / OPENAI_API_KEY
  temperature: 0.0
  max_tokens: 4096

agent:
  mode: "plan_execute"          # react | plan_execute | multiagent
  max_steps: 20                 # 全局步数上限（multiagent 模式下为跨子图汇总上限）
  max_tokens: 200000
  timeout_seconds: 900
  approval: "manual"            # auto | manual
  max_output_chars: 8000

graph:
  checkpointer: "sqlite"        # sqlite | memory | none
  recursion_limit: 50
  interrupt_on: ["write_file", "apply_patch", "run_command", "git_restore"]

guard:
  test_file_policy: "protect"   # protect | allow（§8.8 第 3 条）

agents:
  supervisor_max_hops: 6
  inner_steps:                  # 每角色单次派活的 decide 次数上限
    locator: 6
    repairer: 8
    critic: 2

context:
  max_context_tokens: 30000
  repo_map_max_files: 200
  working_set_expand_hops: 2

sandbox:
  type: "subprocess"            # docker | subprocess（Docker 不可用自动回退）
  image: "python:3.11-slim"     # 仅 docker 模式使用
  network: false
  allow_fallback: true          # docker 不可用时是否允许回退 subprocess
  allowed_commands: ["pytest", "python", "pip", "git", "ls", "cat", "grep", "ruff"]
  denied_commands: ["rm -rf", "curl", "wget", "ssh", "sudo"]
  command_timeout_seconds: 120

store:
  db_path: "./data/runs.db"
  traces_dir: "./data/traces"

mcp:
  enabled: false
  servers: {}

dashboard:
  port: 8502
```

- 配置优先级：命令行参数 > `CODEFIX_*` 环境变量 > `settings.yaml` > 内置默认值。
- 所有业务参数一律走本文件，**代码中无硬编码**。
- `.env.example`：

```dotenv
DEEPSEEK_API_KEY=
# 可选：OpenAI 或兼容端点
# OPENAI_API_KEY=
# OPENAI_BASE_URL=https://api.openai.com/v1
# CODEFIX_MODEL=          # 覆盖模型名
# CODEFIX_SETTINGS=       # 指定另一个 settings.yaml 路径
```

---

## 10. 提示词规格（`config/prompts/`，全部内嵌；缺失或解析失败回退 §10.6）

### 10.1 planner.txt（占位符 `{task}` `{context}`）

```text
你是 CodeFix Agent 的【规划器 Planner】。你的职责是在开始修复前，基于给定的代码上下文制定一份清晰、可执行、最小化的修复计划。

# 任务信息
{task}

# 代码上下文（无 RAG，来自 traceback 栈帧 + AST 大纲 + 符号图）
{context}

# 规划要求
1. 先用 1~3 句话定位最可能的缺陷位置与根因假设（依据 traceback 栈帧、失败测试、代码大纲）。
2. 给出 3~7 条**有序**的具体步骤；每条步骤都应能对应到一次工具调用（读文件 / 搜索 / 打补丁 / 跑测试）。
3. 遵循「最小改动」原则：优先修改导致测试失败的最小代码范围，不要重构无关代码。
4. 必须包含「运行测试验证」的步骤。
5. 不要臆造不存在的文件；只引用上下文中出现或可推断存在的路径。

# 输出格式（严格 JSON，不要包含 markdown 代码块围栏以外的任何文字）
```json
{{
  "steps": ["步骤1", "步骤2", "步骤3"],
  "rationale": "为什么这样规划（根因假设 + 依据）"
}}
```
```

### 10.2 executor.txt（单 Agent 模式 decide 节点；占位符 `{task}` `{plan}` `{observation}`）

```text
你是 CodeFix Agent 的【执行器 Executor】。你通过**工具调用**一步步完成代码修复任务。

# 任务信息
{task}

# 当前计划
{plan}

# 最近的观察结果
{observation}

# 行为准则
1. 每次只做一件明确的事：读文件、搜索、打补丁或跑测试。优先使用 `apply_patch` 做最小修改，避免整文件重写。
2. 修改代码前，务必先 `read_file` 确认原始内容，补丁上下文必须与文件实际内容完全一致。
3. 修改代码后，必须调用 `run_tests` 验证；不要仅凭推理断定修复成功。
4. 若测试仍失败，仔细阅读 traceback，缩小范围，不要重复同样的失败尝试。
5. 任务完成（测试通过）时，调用 `finish` 工具并给出简洁总结。
6. 不要执行与修复无关的命令；不要访问仓库之外的路径。

现在，请根据当前状态选择下一个工具调用。
```

### 10.3 reflector.txt（占位符 `{task}` `{history}` `{observation}`）

```text
你是 CodeFix Agent 的【反思器 Reflector】。你要对最近一次工具执行与测试结果进行诊断，并给出下一步意图。

# 任务信息
{task}

# 执行历史（最近若干步）
{history}

# 最近一次观察结果
{observation}

# 反思要求
1. `analysis`：客观分析上一步/测试输出的含义。若测试失败，指出失败的根本原因假设（结合 traceback 的具体行）。
2. `next_action`：给出**一个**具体、可执行的下一步意图（说明要用哪个工具、操作哪个文件、预期效果）。
3. `should_replan`：当且仅当当前计划明显失效（方向错误、需要换思路、连续多次无进展）时设为 true；否则为 false。
4. 不要泛泛而谈；引用具体的文件名、函数名、错误信息。
5. 若已无更多可行手段，`next_action` 写「结束并说明无法修复的原因」。

# 输出格式（严格 JSON，不要包含额外文字）
```json
{{
  "analysis": "对结果的分析",
  "next_action": "下一步具体意图",
  "should_replan": false
}}
```
```

### 10.4 compact.txt（占位符 `{history}` `{max_chars}`）

```text
你是 CodeFix Agent 的【上下文压缩器 Compressor】。你的职责是把冗长的执行历史压缩成一段**信息无损**的摘要，以便在有限 token 预算内继续推理。

# 待压缩的执行历史
{history}

# 压缩要求
1. 保留：任务目标、已确认的根因、已修改的文件与关键改动、已尝试但失败的方案（避免重复）、当前测试状态。
2. 丢弃：冗长的原始输出、重复的读取内容、无关的中间细节。
3. 用要点列表输出，控制在 {max_chars} 个字符以内。
4. 只输出摘要正文，不要添加解释性前后缀。
```

### 10.5 多 Agent 角色提示词

**supervisor.txt**（占位符 `{task}` `{reports}` `{hops}` `{budget_summary}`）：

```text
你是 CodeFix Agent 多 Agent 模式的【主管 Supervisor】。你没有工具，只能派活和收报告。

# 任务信息
{task}

# 下属已交回的结构化报告
{reports}

# 已派活次数
hops = {hops}（上限 6，超过必须 FINISH）

# 剩余预算
{budget_summary}

# 派活规则
1. 下属之间不直接通信：_locator 只读探索出诊断；_repairer 打补丁并跑测试；_critic 审查 diff 是否对根因、是否碰了测试文件。
2. instruction 必须自包含：下一个下属看不到历史报告全量，你要把必要的关键信息（诊断结论/审查意见/测试状态）蒸馏进 instruction。
3. 测试已通过且 critic 裁决 approve 时，选择 FINISH。
4. 预算不足以下一轮派活时，选择 FINISH 并在 instruction 写明终止原因。

# 输出格式（严格 JSON，不要包含额外文字）
```json
{{
  "next_agent": "locator",
  "instruction": "给该下属的完整指令（自包含）"
}}
```
`next_agent` 只允许四个值：locator | repairer | critic | FINISH。
```

**locator.txt / repairer.txt / critic.txt**（三份结构相同，占位符
`{task}` `{instruction}` `{distilled}` `{context}`；差异只在角色段与报告契约段）：

```text
你是 CodeFix Agent 多 Agent 模式的【定位员 Locator】。（repairer 版此处为【修复员 Repairer】，
critic 版为【审查员 Critic】）

# 任务信息
{task}

# 主管指令
{instruction}

# 主管提供的历史摘要
{distilled}

# 初诊上下文（traceback 栈帧 + 仓库大纲）
{context}

# 行为准则
1. 你只能使用分配给你的工具；每轮只做一件明确的事。
2. Locator：只读探索——read_file/search_code/run_tests 取证，禁止猜测文件内容。
   Repairer：先 read_file 确认再 apply_patch 最小修改；改后必须 run_tests。
   Critic：审查 git_diff 与相关文件——补丁是否针对根因、是否修改了测试文件、是否最小改动。
3. 达成职责即停：把结论写进报告，不要继续消耗步数。

# 报告契约（report 阶段必须按此输出，严格 JSON）
locator:  {{"agent":"locator","status":"ok","summary":"...",
          "data":{{"suspect_files":[...],"root_cause":"...","traceback_targets":[...]}},
          "evidence":"引用了哪些文件/输出"}}
repairer: {{"agent":"repairer","status":"ok","summary":"...",
          "data":{{"patched_files":[...],"test_passed":true,"test_output_tail":"..."}},
          "evidence":"..."}}
critic:   {{"agent":"critic","status":"ok","summary":"...",
          "data":{{"verdict":"approve|reject","reasons":[...],"touched_test_files":false}},
          "evidence":"..."}}
```

### 10.6 解析失败回退（所有结构化输出通用）

- JSON 解析失败 → **重试一次**（重试时附上「上次输出无法解析，请严格输出 JSON」）；
- 再失败 → 回退**内置规则策略**：
  - planner 回退：单步计划 `[「复跑测试定位失败，逐个检查 traceback 目标文件后打最小补丁」]`；
  - reflector 回退：`analysis="规则回退：测试未通过"`，`next_action="继续用 run_tests 验证"`，
    `should_replan=False`；
  - supervisor 回退：`next_agent="FINISH"`（保守收尾）；
  - 角色 report 回退：`status="failed"`，`summary="报告解析失败（规则回退）"`，data 按各角色
    默认值（repairer 的 `test_passed` 回退为 False——**宁可失败也不虚报成功**）。

---

## 11. 评估规格（`eval/`）

### 11.1 Benchmark 任务格式（`tasks.jsonl`，每行一条）

```json
{"task_id":"t001","repo":"eval/benchmarks/repos/repo_001_add_off_by_one",
 "test_command":"python -m pytest -q .","description":"修复 add() 的运算符错误",
 "bug_type":"off_by_one","expected_files":["calc.py"]}
```

### 11.2 基准生成规则（可复现）

- 共 **30 条任务 / 30 个独立小仓库**；每仓库 = 1 个模块文件 + 1 个测试文件；
- **测试永远正确，bug 只注入实现**（这是「测试即奖励」成立的前提）；
- 统一测试命令 `python -m pytest -q .`；
- `generate.py` 内嵌全部任务的 buggy/correct/test 三段源码，**确定性写入**（不依赖随机性），
  完全可复现；生成结果可随仓库提交，无需重复运行（除非需要重建）。

### 11.3 30 条任务全表（复现清单；函数名即被注入 bug 的目标）

| task_id | 仓库目录 | 模块 | bug 类型 | 修复目标 |
|---|---|---|---|---|
| t001 | repo_001_add_off_by_one | calc.py | off_by_one | add() 的运算符错误 |
| t002 | repo_002_range_off_by_one | ranges.py | off_by_one | sum_to() 的边界漏算 |
| t003 | repo_003_multiply_operator | mathops.py | wrong_operator | multiply() 的运算符错误 |
| t004 | repo_004_comparison_operator | compare.py | wrong_operator | is_adult() 的边界比较 |
| t005 | repo_005_swap_variables | swap.py | wrong_variable | ordered_pair() 的参数顺序 |
| t006 | repo_006_missing_return | incr.py | missing_return | increment() 缺少 return |
| t007 | repo_007_index_off_by_one | access.py | off_by_one | second() 的索引错误 |
| t008 | repo_008_string_case | textcase.py | string_case | shout() 的大小写方向 |
| t009 | repo_009_division | divide.py | division_zero | safe_divide() 的分母错误 |
| t010 | repo_010_rounding | rounding.py | rounding | round_up() 的取整方向 |
| t011 | repo_011_dict_default | chars.py | dict_key | count_chars() 的字典默认值 |
| t012 | repo_012_list_mutation | collect.py | list_mutation | collect() 的重复追加 |
| t013 | repo_013_recursion_base | countdown.py | recursion_base | countdown() 的递归递减 |
| t014 | repo_014_boolean_logic | logic.py | boolean_logic | both() 的逻辑运算 |
| t015 | repo_015_type_conversion | convert.py | type_conversion | to_int() 的类型转换 |
| t016 | repo_016_sort_key | sorting.py | sort_key | sort_desc() 的排序方向 |
| t017 | repo_017_slice_bounds | slicing.py | slice_bounds | first_three() 的切片边界 |
| t018 | repo_018_max_min | extremum.py | max_min | largest() 使用了 min |
| t019 | repo_019_string_strip | cleaning.py | string_strip | clean() 只去除了右侧空白 |
| t020 | repo_020_set_ops | sets.py | set_ops | common() 的交集运算 |
| t021 | repo_021_missing_branch | fizzbuzz.py | missing_branch | fizzbuzz() 缺少 15 的分支 |
| t022 | repo_022_fib_formula | fib.py | wrong_formula | fib() 的递推式 |
| t023 | repo_023_palindrome_logic | palindrome.py | wrong_formula | is_palindrome() 的比较逻辑 |
| t024 | repo_024_gcd_return | gcd.py | wrong_return | gcd() 的返回值 |
| t025 | repo_025_lcm_formula | lcm.py | wrong_formula | lcm() 未除以最大公约数 |
| t026 | repo_026_prime_logic | primes.py | boolean_logic | is_prime() 的判断逻辑 |
| t027 | repo_027_factorial_init | factorial.py | wrong_init | factorial() 的初始值 |
| t028 | repo_028_bsearch_bounds | bsearch.py | wrong_branch | bsearch() 的区间更新方向 |
| t029 | repo_029_bsort_return | bsort.py | wrong_return | bsort() 返回了原列表 |
| t030 | repo_030_sum_total | total.py | wrong_operator | total() 未累加 |

**两个完整样例**（其余 28 条按同一模式构造：buggy 与 correct 仅差一两处、测试断言正确行为）：

```python
# t001 repo_001_add_off_by_one/calc.py（buggy）      # 正确版本          # test_calc.py
def add(a, b):                                        # return a + b      # from calc import add
    return a - b                                      #                   #
# 修复 add() 的运算符错误                                                # def test_add():
                                                                       #     assert add(2, 3) == 5

# t002 repo_002_range_off_by_one/ranges.py（buggy）   # 正确版本          # test_ranges.py
def sum_to(n):                                        # range(1, n+1)     # from ranges import sum_to
    total = 0                                         #                   #
    for i in range(1, n):                             #                   # def test_sum_to():
        total += i                                    #                   #     assert sum_to(5) == 15
    return total
```

### 11.4 指标与报告
- `pass@1`、`avg_steps`、`avg_tokens`、`avg_cost_usd`、`avg_duration_ms`、
  `tool_call_valid_rate`（工具参数过 schema 校验比例）、`approval_rate`；
- 失败分类：`no_progress` / `budget_exceeded` / `wrong_file` / `test_still_failing` / `tool_error`；
- 报告 `report.json`（机读）+ `report.md`（人读），**必须包含四模式对比**（§8.12）。

---

## 12. 安全与沙箱（强制）

1. **默认受限 subprocess 沙箱**（`type=subprocess`）：cwd 强制在仓库内；命令白名单外拒绝、
   黑名单优先；强制超时；子进程环境变量**只透传白名单**
   `("PATH","HOME","LANG","LC_ALL","TMPDIR","TEMP","TMP","SYSTEMROOT")`
   + `PYTHONIOENCODING=utf-8` + `PYTHONDONTWRITEBYTECODE=1`（宿主密钥不进子进程）；
   POSIX 下 rlimit（CPU 60s / 内存 2GB / 单文件 64MB）。
   局限必须写进模块 docstring：无真正文件系统/网络隔离，安全边界主要靠 Guard + 审批。
2. **Docker 沙箱（可选）**：`docker run --rm --network none --memory 2g --cpus 2
   -v <repo>:/workspace -w /workspace <image> sh -lc "<command>"`；
   `available()` 探测 CLI 与守护进程；不可用且 `allow_fallback=true` 时回退 subprocess 并记警告。
3. 禁止路径穿越：所有文件路径 `resolve()` 后必须在仓库内。
4. **测试文件保护**：§8.8 第 3 条；auto 模式下写测试文件 = DENY。
5. 危险工具必须 `requires_approval=True` 并经 interrupt 挂起。
6. 密钥、`.env` 内容禁止写入日志、轨迹与事件流。
7. 沙箱内不得访问宿主网络与宿主文件系统（Docker 模式除挂载目录外）。

---

## 13. Trace 与可观测性（强制）★

### 13.1 事件流格式（`data/traces/{run_id}.events.jsonl`，每行一个 JSON 事件）

```json
{"ts": "2026-12-02T07:00:00+08:00", "run_id": "run-xxxx", "seq": 0,
 "event": "run_start", "agent": "", "data": {"mode": "multiagent", "task": {...}}}
```

| event 类型 | agent | data 必含键 | 何时发出 |
|---|---|---|---|
| `run_start` | — | mode, task | create_run 后 |
| `node_enter` / `node_exit` | 角色名 | node, elapsed_ms(exit) | 每个图节点进出 |
| `llm_call` | 调用方角色 | model, prompt_tokens, completion_tokens | 每次 LLM 调用返回 |
| `tool_call` | 角色名 | tool, args | guard ALLOW 后执行前 |
| `tool_result` | 角色名 | tool, ok, exit_code?, duration_ms | 工具返回（对应 steps 表一行） |
| `approval_request` / `approval_decision` | 角色名 | tool, args / approved, decided_by | interrupt 挂起 / 决策后 |
| `agent_report` | 子角色名 | 完整 AgentReport | 子图 report 节点收尾 |
| `run_end` | — | status, success, steps, tokens, cost_usd, usage_by_agent | finish_run |

### 13.2 可观测性基线
- 日志统一写 **stderr**（结构化），stdout 留给 CLI 结果；
- 每 Run 记录 `run_id`、每步 `state/agent/thought/tool/args/observation/ok/elapsed_ms/tokens`；
- `replay`：优先从 `.events.jsonl` 重建完整 Step 序列（含角色归属）；事件文件缺失时
  降级回退读 `steps` 表。

---

## 14. 错误处理与降级（强制）

- LLM 调用失败：指数退避重试 ≤2 次 → 仍失败记为错误 Observation，不中断 Run；
- 结构化输出解析失败：重试一次 → 回退规则策略（§10.6；supervisor 回退 FINISH）；
- 工具失败：转 `ToolResult(ok=False)` 作为 Observation 反馈反思；
- 沙箱不可用：docker 失败且允许回退 → 切 subprocess 并记警告；否则 Run 失败；
- 预算耗尽：`status=BUDGET_EXCEEDED`/`TIMEOUT`，保存已有轨迹与补丁；
- Run 级异常：捕获一切异常落库为 `FAILED` 的 RunResult（final_output 带 `[运行异常]` 前缀）。

---

## 15. 测试要求（`tests/`；`pytest -m "not llm"` 必须全绿，LLM 全部 Mock）

- **Unit**：数据模型；Guard 规则（预算/命令/路径/**测试文件保护**/审批判定）；
  traceback 解析；AST/符号图；RunStore/TraceStore 读写与**事件回放**；工具与 diff 应用；
  审批状态机；指标计算；规划/反思 JSON 解析与回退；**supervisor 受限 JSON 解析与 FINISH 回退**；
  **AgentReport 蒸馏与校验**。
- **Integration**：registry + 沙箱；ContextManager + Planner；RunStore + AgentRunner（FakeLLM 全流程，
  三种模式各一条）；子图装配与角色注册表（**断言 locator 的 schemas 不含 write_file**）。
- **Graph**：节点纯函数单测；条件边路由；Checkpointer 中断/恢复；
  interrupt 审批阻塞与 resume（含**子图内 interrupt**）。
- **E2E**：玩具仓库完整 Run（react 与 multiagent 各一条，FakeLLM 驱动）；
  **防死循环注入**：把 supervisor 提示词改坏 → 断言 FINISH 回退且 hops 不超上限。
- 必含用例：沙箱拒绝非法命令；预算耗尽正确标记；审批阻塞/拒绝后继续；
  **auto 模式写 test 文件被 DENY**；**repairer 报告 test_passed=False 时 success=False**。
- 涉及异步用 `pytest-asyncio`；FakeLLM（脚本化 Mock）放 `tests/fixtures/llm.py`。

---

## 16. 工程约定（强制）★

### 16.1 语言与风格
- Python 3.11+；全部函数带类型注解；`ruff` line-length=100，
  `select=["E","F","I","N","W","UP"]`；提交前 `ruff check` + `pytest -m "not llm"` 通过。
- 命名：包/模块 snake_case；类 PascalCase；常量 UPPER_SNAKE。
- 禁止业务代码硬编码 provider/路径；一律走 `settings.yaml`。

### 16.2 注释规范（**把阅读者当成傻子教**——本项目的最高优先级约定之一）

**总原则**：docstring 回答「是什么、怎么用」；行内注释回答「为什么」。
假设读者不了解 LangGraph 内部机制、不了解本仓库调用链——第一次出现的概念必须在注释处展开解释。

**A. 模块级 docstring（五要素，缺一不可）**：

```python
"""<一句话职责>。

架构位置：本模块属于<层级>，上游是谁、下游是谁（被谁调用、调用谁）。
依赖边界：允许依赖 <...>；禁止依赖 <...>（违反即架构破坏）。
关键概念：<本模块首次出现的机制概念，用 2~5 行展开解释。例如：
    - "归约器（reducer）"：LangGraph 中多个节点写同一状态字段时的合并策略；
      Annotated[list[X], add] 表示"追加合并"而不是"整体覆盖"。
    - "interrupt()"：LangGraph 的挂起原语，抛出后图执行暂停并把控制权交还调用方，
      状态由 Checkpointer 持久化，之后用 Command(resume=...) 从同一位置恢复。>
"""
```

**B. 类 docstring（四要素）**：职责一句话 / 关键属性逐个说明（含单位与默认值）/
生命周期（谁创建、谁关闭、是否可复用）/ 并发与可变状态说明。

**C. 函数/方法 docstring（六段模板，公共与私有函数一律遵守）**：

```python
def transfer_money(account_from: str, amount_cents: int) -> Receipt:
    """把一笔钱从一个账户转进默认收款账户。

    一段话总述：这个函数存在的目的、在整条调用链中的位置。

    Args:
        account_from: 转出账户号（10 位数字字符串，不带校验位；
            前缀 9 开头表示测试账户，走免审通道）。
        amount_cents: 金额，**单位是分**（整数；传元会放大 100 倍造成事故；
            上限 1_000_000_00 分 = 100 万元）。

    Returns:
        Receipt 数据类：字段含 receipt_id（回执号）、settled_at（ISO 时间戳）。
        余额不足时**不抛异常**，返回 ok=False 的回执（调用方需检查）。

    Raises:
        AccountFrozen: 转出账户被冻结时抛出，此时资金未动。

    Side Effects:
        写 runs.db 的 transfers 表；调用下游支付网关（真实扣款）；
        修改 self._balance_cache。

    Example:
        >>> receipt = transfer_money("9123456789", 19900)
        >>> receipt.ok
        True
    """
```

**D. 行内注释「傻子教学」规则**：
1. 每个 `if/elif/else` 分支前：一句话说明**什么条件会走进来、为什么需要这个分支**；
2. 每个 `for/while` 前：遍历什么、预期规模、终止条件；
3. 每个 `except` 块内：**吞还是抛、为什么可以吞**（例如「Guard 已在更上层拦截，
   这里兜底仅为防御性编程」）；
4. 每个数据变换/切片/魔法数字：来源与含义（如 `60_000  # 单条命令超时上限，单位毫秒，
   来自 settings.sandbox.command_timeout_seconds`）；
5. 每个 `return` 若不明显：说明返回值去向（谁消费它）；
6. 首次出现的框架概念处展开解释（reducer / interrupt / checkpointer / subgraph 状态映射）；
7. **禁止无意义注释**（如 `# 加一`）；注释与代码不一致比没注释更糟，改代码必须同步改注释。

**E. 验收方式**：代码评审抽查：随机抽 10 个函数对照 C 模板六段齐全、
抽 3 个模块对照 A 模板五要素齐全（§17 验收项）。

### 16.3 分模块原则
模块间只通过 `core/types.py` 数据模型与公开接口交互；`cli/` 不得直接碰 `sandbox/`；
`context/` 不得依赖 `store/`；子图节点不得绕过 `Guard` 调工具。

---

## 17. 验收标准（Acceptance Criteria，可测试）

- **AC1** `codefix run --repo <toy_repo> --test "python -m pytest -q ." --approve auto`
  修复注入 bug，退出码 0（react 与 plan_execute 模式）。
- **AC2** `codefix eval` 产出 `report.json/md`，含 pass@1 与基线对比。
- **AC3** Dashboard 展示 Runs / 轨迹时间线（按角色着色）/ Diff / 审批 / 评估（四模式对比）/ Overview 六页。
- **AC4** 沙箱拦截 `denied_commands`，返回错误 Observation 而非执行。
- **AC5** `--approve manual` 下写文件/补丁暂停等审批；拒绝后 Run 继续（换策略）。
- **AC6** 全仓库 grep 无 `embedding` / `chromadb` / `faiss` / `sentence-transformers`。
- **AC7** 超过 `max_steps`/`max_tokens`/`timeout_seconds` 时正确标记 `BUDGET_EXCEEDED`。
- **AC8** `ruff check` 无错误，`pytest -m "not llm"` 全绿。
- **AC9** `codefix runs replay <run_id>` 从**事件流**重建完整 Step 序列（含角色归属）。
- **AC10** 图由 LangGraph StateGraph 实现；中断后同 `run_id` 从 Checkpointer 恢复（含子图内中断）。
- **AC11** 所有模块/类/公共与私有函数带中文 docstring（§16.2 模板）。
- **AC12** `--mode multiagent` 下 supervisor 只输出受限 JSON；解析失败回退 FINISH。
- **AC13** **权限隔离**：断言 locator 的 `schemas_for` 不含 `write_file`/`apply_patch`；
  critic 不含任何写工具；supervisor 工具列表为空。
- **AC14** 防死循环：把 supervisor 提示词改坏（Mock 返回垃圾）→ Run 以
  `MAX_HOPS`/FINISH 终止，不无限循环。
- **AC15** 测试文件保护：auto 模式下 `apply_patch` 目标为 `test_calc.py` → DENY +
  错误观察（单测 `test_guard.py -k test_file`）。
- **AC16** 预算分账：multiagent 一次 Run 后 `usage_by_agent` 各角色之和 == 全局 usage。
- **AC17** 事件 trace：一次 Run 产出完整 `.events.jsonl`（run_start→…→run_end），
  replay 与 steps 表内容一致。
- **AC18** 四模式对比报告：`eval --baseline single_shot` 产出含
  `single_shot/react/plan_execute/multiagent` 四列对比的 markdown 表。
- **AC19** 注释规范抽查通过（§16.2 E 的抽查流程）。

---

## 18. 扩展点（保留接口，本期不实现）
- 子 Agent 并行执行（fan-out）；Planner/Executor/Critic 进一步拆分粒度；
- 多语言仓库；远程沙箱；Postgres Checkpointer；EpisodicMemory 接入主流程；
- 真实 Issue 扩充基准（数百条规模才具备说服力）。

---

## 19. 交付物清单
1. 完整源码（按 §6 目录结构，含 `core/agents/`）。
2. `config/settings.yaml`（§9 全文）+ `config/prompts/`（§10 八份提示词）+ `.env.example`。
3. `eval/benchmarks/`：30 条任务（§11.3 全表）+ 对应仓库快照 + generate.py。
4. `tests/`：unit / integration / e2e（`-m "not llm"` 全绿，覆盖 §15 全部必含用例）。
5. `README.md`：安装、配置、运行（三种模式）、评估（四模式对比）、验收对照。
6. 评估报告样例（`report.json` / `report.md`，注明实际跑过的任务子集——**禁止用小样本
   pass@1 冒充全量结论**）。
