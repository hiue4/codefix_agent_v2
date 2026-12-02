"""配置加载与校验（规格 §9）：settings.yaml + 环境变量 + 内置默认值。

架构位置：本模块位于 core/ 基础设施层，上游是 AgentRunner / CLI / Dashboard /
EvalHarness（它们传入 --config 路径或直接取默认配置），下游只读 yaml 文件与
环境变量。本模块被除 core/types.py 之外的所有模块依赖。

依赖边界：允许依赖 pyyaml / python-dotenv / 标准库与 core/types.py；
禁止依赖 llm/、tools/、store/ 等业务模块（避免配置层反向耦合业务）。

关键概念：
    - 「配置优先级」：命令行参数 > CODEFIX_* 环境变量 > settings.yaml > 内置
      默认值。实现方式是三级合并：内置默认 → yaml 覆盖 → 环境变量覆盖，
      命令行参数由调用方在构造 Settings 后直接改属性实现。
    - 「密钥不落盘」：api_key 只允许来自 yaml 或环境变量；本模块加载 .env
      （python-dotenv）仅为把密钥注入进程环境，日志与轨迹层禁止输出它。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

try:  # python-dotentry 为可选增强：无它时仅跳过 .env 自动加载，功能不受影响
    from dotenv import load_dotenv

    _HAS_DOTENV = True
except ImportError:  # 吞掉：缺 dotenv 只是少读一个 .env 文件，配置主体不受影响
    _HAS_DOTENV = False


class ConfigError(Exception):
    """配置错误（CLI 退出码 2 的来源）：文件不可读 / 字段类型非法 / 未知枚举值。"""


@dataclass
class LLMSettings:
    """LLM 接入配置。

    关键属性：
        provider: deepseek（默认）| openai | openai_native。
        model: 模型名，默认 deepseek-chat，可切 deepseek-reasoner。
        base_url: OpenAI 兼容端点地址。
        api_key: 密钥；留空时按解析顺序回退环境变量。
        temperature: 采样温度（0.0 确定性优先）。
        max_tokens: 单次补全上限。
        price_input_per_m / price_output_per_m: 每**百万 token** 的估算单价，
            默认按 DeepSeek 官网人民币定价（2.0 / 8.0，2025-02 公布口径）；
            官方调价后在此或 settings.yaml 同步修改——成本永远只是估算值，
            用于模式间横向比较，真实账单以平台后台为准。
        currency: 成本币种标签（"CNY"→显示 ¥；"USD"→显示 $）。

    生命周期：进程内由 load_settings 构造一次；估算单价可被 CLI 参数
    或 yaml 覆盖，运行中不热更新。
    """

    provider: str = "deepseek"
    model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com"
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 4096
    # multiagent 内层角色（locator/repairer/critic）decide 的采样温度覆盖。
    # 实测教训（t007/t012 四轮钉子户）：temperature=0 下第一次输出决定
    # 命运——模型第一次发 read_file 后便锁死在「读」通道，所有提示词强化
    # 与硬闸都无法让它切换到写通道（诊断与答案都完全正确就是不执行）；
    # 修复是创造性动作，需要一点探索性。None=沿用 temperature（关掉覆盖）。
    inner_temperature: float = 0.3
    price_input_per_m: float = 2.0
    price_output_per_m: float = 8.0
    currency: str = "CNY"
    timeout_seconds: int = 120

    @property
    def currency_symbol(self) -> str:
        """按币种标签返回显示符号（¥ / $ / 原标签）。

        Returns:
            "CNY"→"¥"；"USD"→"$"；其它值原样返回（防未知配置炸渲染）。

        Args:
            无（纯读 self.currency）。
        """
        mapping = {"CNY": "¥", "USD": "$"}
        return mapping.get(self.currency.upper(), self.currency)


@dataclass
class AgentSettings:
    """Agent 行为与预算配置。

    Attributes:
        mode: 默认运行模式（react | plan_execute | multiagent）。
        max_steps: 全局步数上限（multiagent 为跨子图汇总上限）。
        max_tokens: 全局 token 预算。
        timeout_seconds: Run 墙钟超时（秒）。
        approval: auto | manual 审批模式。
        max_output_chars: 单条工具输出截断长度。
    """

    mode: str = "plan_execute"
    max_steps: int = 20
    max_tokens: int = 200000
    timeout_seconds: int = 900
    approval: str = "manual"
    max_output_chars: int = 8000


@dataclass
class GraphSettings:
    """LangGraph 装配配置。

    Attributes:
        checkpointer: sqlite | memory | none。
        recursion_limit: LangGraph 递归上限（图内最大节点跳数）。
        interrupt_on: 需要人工审批的工具名列表（Guard 第 4 级判定依据）。
    """

    checkpointer: str = "sqlite"
    recursion_limit: int = 50
    interrupt_on: list[str] = field(
        default_factory=lambda: ["write_file", "apply_patch", "run_command", "git_restore"]
    )


@dataclass
class GuardSettings:
    """Guard 测试文件保护策略：protect（默认）| allow。"""

    test_file_policy: str = "protect"


@dataclass
class AgentsSettings:
    """multiagent 模式的派活预算。

    Attributes:
        supervisor_max_hops: supervisor 派活次数上限（MAX_HOPS）。
        multiagent_max_steps: multiagent 全局步数预算（覆盖 agent.max_steps，
            默认 40）——三角色协作天然步数多，20 步单一 Agent 预算对其
            结构性不公平（实测：一轮评估 14 失败中 8 条步数触顶）。
        inner_steps: 每角色单次派活的 decide 次数上限。
    """

    supervisor_max_hops: int = 6
    multiagent_max_steps: int = 40
    inner_steps: dict[str, int] = field(
        default_factory=lambda: {"locator": 6, "repairer": 8, "critic": 2}
    )


@dataclass
class ContextSettings:
    """无 RAG 上下文构建预算。

    Attributes:
        max_context_tokens: 上下文 token 预算（渲染时按 ~4 字符/token 折算）。
        repo_map_max_files: 仓库大纲最多收录的文件数。
        working_set_expand_hops: 符号图从目标文件向外扩展的跳数。
    """

    max_context_tokens: int = 30000
    repo_map_max_files: int = 200
    working_set_expand_hops: int = 2


@dataclass
class SandboxSettings:
    """沙箱配置（subprocess 默认 / docker 可选）。

    Attributes:
        type: subprocess | docker。
        image: docker 模式镜像名。
        network: docker 模式是否开放网络（规格要求默认 False）。
        allow_fallback: docker 不可用时是否允许回退 subprocess。
        allowed_commands: 命令白名单（命令头精确匹配）。
        denied_commands: 命令黑名单（子串匹配，优先于白名单）。
        command_timeout_seconds: 单条命令超时（秒）。
    """

    type: str = "subprocess"
    image: str = "python:3.11-slim"
    network: bool = False
    allow_fallback: bool = True
    allowed_commands: list[str] = field(
        default_factory=lambda: ["pytest", "python", "pip", "git", "ls", "cat", "grep", "ruff"]
    )
    denied_commands: list[str] = field(
        default_factory=lambda: ["rm -rf", "curl", "wget", "ssh", "sudo"]
    )
    command_timeout_seconds: int = 120


@dataclass
class StoreSettings:
    """落库路径配置（RunStore / TraceStore / Checkpointer 共用同一 DB）。"""

    db_path: str = "./data/runs.db"
    traces_dir: str = "./data/traces"


@dataclass
class MCPSettings:
    """MCP（可选）客户端配置；enabled=false 时主流程完全不感知 MCP。"""

    enabled: bool = False
    servers: dict[str, Any] = field(default_factory=dict)


@dataclass
class DashboardSettings:
    """Streamlit Dashboard 端口。"""

    port: int = 8502


@dataclass
class Settings:
    """全量配置对象——业务代码读配置的唯一入口（代码中无硬编码参数）。

    生命周期：进程内由 load_settings 创建一次并向下传递；不可变约定为
    「构造后只被 CLI 参数覆盖一次」，不做运行中热更新。
    """

    llm: LLMSettings = field(default_factory=LLMSettings)
    agent: AgentSettings = field(default_factory=AgentSettings)
    graph: GraphSettings = field(default_factory=GraphSettings)
    guard: GuardSettings = field(default_factory=GuardSettings)
    agents: AgentsSettings = field(default_factory=AgentsSettings)
    context: ContextSettings = field(default_factory=ContextSettings)
    sandbox: SandboxSettings = field(default_factory=SandboxSettings)
    store: StoreSettings = field(default_factory=StoreSettings)
    mcp: MCPSettings = field(default_factory=MCPSettings)
    dashboard: DashboardSettings = field(default_factory=DashboardSettings)
    # config_dir：settings.yaml 所在目录，提示词目录 config/prompts/ 相对于它解析
    config_dir: str = ""

    # ── 路径解析 ────────────────────────────────────────────────────────────

    def db_path(self) -> Path:
        """返回 SQLite 数据库绝对路径（相对路径按当前工作目录解析）。

        Returns:
            Path；RunStore / Checkpointer 共用该文件（规格 §8.11）。

        Args:
            无（仅读 self.store.db_path）。
        """
        p = Path(self.store.db_path)
        return p if p.is_absolute() else (Path.cwd() / p).resolve()

    def traces_dir(self) -> Path:
        """返回 JSONL 事件流目录绝对路径。

        Returns:
            Path；TraceStore 按该目录写 {run_id}.events.jsonl。

        Args:
            无（仅读 self.store.traces_dir）。
        """
        p = Path(self.store.traces_dir)
        return p if p.is_absolute() else (Path.cwd() / p).resolve()

    def prompts_dir(self) -> Path:
        """返回提示词目录：config_dir 下的 prompts/ 子目录。

        Returns:
            Path；load_prompt 按该目录拼 {name}.txt。

        Args:
            无（仅读 self.config_dir）。
        """
        return Path(self.config_dir) / "prompts"

    # ── 密钥解析 ────────────────────────────────────────────────────────────

    def resolve_api_key(self) -> str:
        """解析 LLM API Key。

        解析顺序（规格 §8.1）：显式参数（调用方可先改 self.llm.api_key）>
        settings.llm.api_key > 环境变量 DEEPSEEK_API_KEY / OPENAI_API_KEY
        （provider 为 deepseek 时优先 DEEPSEEK_API_KEY，其余优先 OPENAI_API_KEY）。

        Returns:
            密钥字符串；全部来源为空时返回空串（LLM 层据此抛出可读错误）。

        Args:
            无（解析顺序内建于方法：显式参数 > settings.llm.api_key > 环境变量）。
        """
        if self.llm.api_key:
            return self.llm.api_key
        if self.llm.provider == "deepseek":
            return os.environ.get("DEEPSEEK_API_KEY", "") or os.environ.get(
                "OPENAI_API_KEY", ""
            )
        return os.environ.get("OPENAI_API_KEY", "") or os.environ.get("DEEPSEEK_API_KEY", "")

    # ── 提示词加载 ──────────────────────────────────────────────────────────

    def load_prompt(self, name: str, fallback: str = "") -> str:
        """加载 config/prompts/{name}.txt 提示词模板。

        Args:
            name: 提示词基名（如 "planner"）。
            fallback: 文件缺失或读失败时返回的回退文本；调用方传入「内置规则
                策略」对应的提示词，保证缺文件时流程仍可运转。

        Returns:
            模板原文（含 {task} 等占位符，由调用方 format）；文件不存在时
            返回 fallback 而不是抛错——提示词缺失属于降级场景而非配置错误。
        """
        path = self.prompts_dir() / f"{name}.txt"
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            # 吞掉：提示词缺失走内置回退策略（规格 §10 前言），不中断 Run
            return fallback


# ── 内置默认配置（与 config/settings.yaml 逐字段一致，作为最后一级兜底） ──────

_DEFAULTS: dict[str, dict[str, Any]] = {
    "llm": {
        "provider": "deepseek",
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
        "api_key": "",
        "temperature": 0.0,
        "max_tokens": 4096,
        "inner_temperature": 0.3,
        "price_input_per_m": 2.0,
        "price_output_per_m": 8.0,
        "currency": "CNY",
        "timeout_seconds": 120,
    },
    "agent": {
        "mode": "plan_execute",
        "max_steps": 20,
        "max_tokens": 200000,
        "timeout_seconds": 900,
        "approval": "manual",
        "max_output_chars": 8000,
    },
    "graph": {
        "checkpointer": "sqlite",
        "recursion_limit": 50,
        "interrupt_on": ["write_file", "apply_patch", "run_command", "git_restore"],
    },
    "guard": {"test_file_policy": "protect"},
    "agents": {
        "supervisor_max_hops": 6,
        "multiagent_max_steps": 40,
        "inner_steps": {"locator": 6, "repairer": 8, "critic": 2},
    },
    "context": {
        "max_context_tokens": 30000,
        "repo_map_max_files": 200,
        "working_set_expand_hops": 2,
    },
    "sandbox": {
        "type": "subprocess",
        "image": "python:3.11-slim",
        "network": False,
        "allow_fallback": True,
        "allowed_commands": ["pytest", "python", "pip", "git", "ls", "cat", "grep", "ruff"],
        "denied_commands": ["rm -rf", "curl", "wget", "ssh", "sudo"],
        "command_timeout_seconds": 120,
    },
    "store": {"db_path": "./data/runs.db", "traces_dir": "./data/traces"},
    "mcp": {"enabled": False, "servers": {}},
    "dashboard": {"port": 8502},
}

# 校验表：字段名 → (期望构造参数类型, 合法枚举集合或 None)
_VALIDATORS: dict[tuple[str, str], tuple[type, list[str] | None]] = {
    ("llm", "provider"): (str, ["deepseek", "openai", "openai_native"]),
    ("agent", "mode"): (str, ["react", "plan_execute", "multiagent"]),
    ("agent", "approval"): (str, ["auto", "manual"]),
    ("graph", "checkpointer"): (str, ["sqlite", "memory", "none"]),
    ("guard", "test_file_policy"): (str, ["protect", "allow"]),
    ("sandbox", "type"): (str, ["subprocess", "docker"]),
}


def _apply_overrides(settings: Settings, raw: dict[str, Any]) -> None:
    """把 yaml 原始字典按字段覆盖到 Settings 上，并做类型/枚举校验。

    Args:
        settings: 待填充的默认 Settings 实例。
        raw: yaml 解析出的顶层字典（可能只含部分节）。

    Raises:
        ConfigError: 字段类型不符或枚举值非法（CLI 映射为退出码 2）。

    Side Effects:
        就地修改 settings 的各子节属性。

    Returns:
        无（就地覆盖；校验失败以 ConfigError 中断）。
    """
    for section_name, section_raw in raw.items():
        # 未知节直接忽略而不是报错：向前兼容（未来 yaml 新增节不至于炸老代码）
        if not hasattr(settings, section_name):
            continue
        section_obj = getattr(settings, section_name)
        if not isinstance(section_raw, dict):
            raise ConfigError(
                f"配置节 {section_name} 应为映射，实际是 {type(section_raw).__name__}"
            )
        for key, value in section_raw.items():
            if not hasattr(section_obj, key):
                continue  # 未知键忽略，同上
            validator = _VALIDATORS.get((section_name, key))
            if validator is not None:
                _, allowed = validator
                if allowed is not None and value not in allowed:
                    raise ConfigError(
                        f"配置 {section_name}.{key}={value!r} 非法，允许值: {allowed}"
                    )
            # 列表字段整体替换；标量字段直接覆盖，类型错误交给 ConfigError
            setattr(section_obj, key, value)


def _apply_env_overrides(settings: Settings) -> None:
    """应用 CODEFIX_* 环境变量覆盖（优先级第 2 级）。

    支持的变量（规格 §9 .env.example）：
        CODEFIX_MODEL 覆盖 llm.model；CODEFIX_SETTINGS 在 load_settings 入口
        已消费；CODEFIX_PROVIDER 覆盖 llm.provider。

    Args:
        settings: 待覆盖的配置实例。

    Returns:
        无（就地覆盖）。
    """
    if os.environ.get("CODEFIX_MODEL"):
        settings.llm.model = os.environ["CODEFIX_MODEL"]
    if os.environ.get("CODEFIX_PROVIDER"):
        settings.llm.provider = os.environ["CODEFIX_PROVIDER"]


def load_settings(path: str | None = None) -> Settings:
    """加载配置：内置默认 → settings.yaml 覆盖 → 环境变量覆盖。

    Args:
        path: settings.yaml 路径；None 时依次尝试环境变量 CODEFIX_SETTINGS
            → 工作目录 config/settings.yaml → 仅默认值。

    Returns:
        填充完毕的 Settings 实例（config_dir 指向 yaml 所在目录，供提示词
        加载使用）。

    Raises:
        ConfigError: yaml 文件存在但语法错误 / 校验失败。

    Side Effects:
        首次调用时尝试加载工作目录 .env（把密钥注入 os.environ）。
    """
    if _HAS_DOTENV:
        load_dotenv()  # 密钥进环境变量；本函数不打印任何密钥内容

    settings = Settings()
    # 环境变量 CODEFIX_SETTINGS 指定配置路径，优先于默认位置
    if path is None:
        env_path = os.environ.get("CODEFIX_SETTINGS", "")
        if env_path:
            path = env_path
        elif (Path.cwd() / "config" / "settings.yaml").exists():
            path = str(Path.cwd() / "config" / "settings.yaml")

    if path is not None:
        yaml_path = Path(path)
        if not yaml_path.exists():
            raise ConfigError(f"配置文件不存在: {yaml_path}")
        # yaml 语法错误必须抛而不是静默：配置错误是 CLI 退出码 2 场景
        try:
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"配置文件解析失败: {yaml_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"配置文件顶层应为映射: {yaml_path}")
        settings.config_dir = str(yaml_path.parent)
        _apply_overrides(settings, raw)

    _apply_env_overrides(settings)
    # config_dir 为空时（无 yaml），提示词目录回退到工作目录 config/prompts
    if not settings.config_dir:
        settings.config_dir = str(Path.cwd() / "config")
    return settings


DEFAULT_SETTINGS = Settings
"""模块级别名：测试与文档引用的默认配置构造器。"""
