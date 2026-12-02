"""ContextCompressor：调 LLM 把执行历史压缩为摘要（规格 §10.4 + §8.5 第 3 条）。

架构位置：本模块属于 memory/ 记忆层。上游是 core/ 的提示词组装处（历史过长
时用摘要替代全量塞入 decide/reflect 提示词）；下游依赖 llm/base_llm 的
BaseLLM 协议（LLM 路线）与 core/settings 的提示词加载（compact.txt）。

依赖边界：允许依赖标准库 + core/types.py + core/settings.py +
llm/base_llm（仅协议，不依赖具体 provider）；禁止依赖 store/ 与任何
embedding 库（LLM 失败的回退路径是纯规则截断，规格 §1.3 红线内闭环）。

关键概念：
    - 「压缩替代塞全量」：历史越长提示词越贵、注意力越糊——把老历史压缩成
      摘要再继续推理，是 token 预算下的标准做法（规格 §8.5 第 3 条）。
    - 「双路兜底」：LLM 路（config/prompts/compact.txt 模板，占位符
      {history} {max_chars}）失败时（网络/超时/空返回）一律回退纯规则截断
      摘要——逻辑与 ContextManager.compact **完全一致**（每步一行、超预算
      从最老的步丢）。压缩器自身永不抛错、永不中断 Run（规格 §14 精神）。
"""

from __future__ import annotations

from codefix.core.settings import Settings
from codefix.core.types import Message, Step
from codefix.llm.base_llm import BaseLLM

# 内置回退提示词（规格 §10.4 compact.txt 原文）：config/prompts/compact.txt
# 缺失时使用——提示词缺失属降级场景而非配置错误（规格 §10 前言）。
_PROMPT_FALLBACK = (
    "你是 CodeFix Agent 的【上下文压缩器 Compressor】。你的职责是把冗长的执行历史压缩成"
    "一段信息无损的摘要，以便在有限 token 预算内继续推理。\n"
    "\n"
    "# 待压缩的执行历史\n"
    "{history}\n"
    "\n"
    "# 压缩要求\n"
    "1. 保留：任务目标、已确认的根因、已修改的文件与关键改动、"
    "已尝试但失败的方案（避免重复）、当前测试状态。\n"
    "2. 丢弃：冗长的原始输出、重复的读取内容、无关的中间细节。\n"
    "3. 用要点列表输出，控制在 {max_chars} 个字符以内。\n"
    "4. 只输出摘要正文，不要添加解释性前后缀。\n"
)

# 进 LLM 提示词的单步截断长度，单位：字符。经验值（非 settings 字段）：
# 8000 字符预算下单步 500 字符，20 步历史约 1 万字符，提示词体积可控。
_STEP_PROMPT_CHARS = 500

# 规则回退的单步摘要截断长度，单位：字符。来源：交付契约规定（与
# ContextManager.compact 的每步 200 字符约定一致）。
_STEP_SUMMARY_CHARS = 200


def _render_history(history: list[Step], per_step_chars: int) -> str:
    """把 Step 列表渲染为『#N [state/tool] 一行摘要』的多行文本。

    与 context/manager._render_step_line 的渲染约定保持一致（任务契约要求
    compressor 的规则回退与 ContextManager.compact 同逻辑）——两处各自持有
    一份实现以维持包间零依赖，改格式时需同步改两处。

    Args:
        history: 轨迹步列表（按步序）。
        per_step_chars: 单步主体截断长度，单位：字符。

    Returns:
        多行文本（每行一个 Step）；空 history 返回空串。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        >>> from codefix.core.types import Step
        >>> print(_render_history([Step(idx=1, state="execute",
        ...     tool="run_tests", observation="1 failed")], 50))
        #1 [execute/run_tests] 1 failed
    """
    lines: list[str] = []
    # 渲染顺序 = 步序（最老在前）：人读与 LLM 读都按时间线理解
    for step in history:
        # 主体优先级：thought（意图）> observation（结果）> tool 名（兜底）
        body = step.thought or step.observation or step.tool or ""
        # 压掉换行/连续空白再截断：保证「一行摘要」真的是一行
        body = " ".join(body.split())[:per_step_chars]
        # 工具步标 [state/tool]，非工具步只标 [state]
        head = f"#{step.idx} [{step.state}" + (f"/{step.tool}" if step.tool else "") + "]"
        lines.append(f"{head} {body}".rstrip())
    return "\n".join(lines)


def _rule_compact(history: list[Step], max_chars: int) -> str:
    """纯规则截断摘要（与 ContextManager.compact 同逻辑的任务侧镜像）。

    LLM 不可用时的兜底：每步一行、超预算从最老的步丢。与 context/manager
    的 compact 在渲染格式与丢弃方向上保持一致，保证两条压缩路线产出可
    互换的摘要，下游无需区分来源。

    Args:
        history: 轨迹步列表。
        max_chars: 输出字符预算，单位：字符。

    Returns:
        压缩后的多行文本；预算装不下任何完整步时返回空串。

    Raises:
        无。

    Side Effects:
        无。

    Example:
        >>> from codefix.core.types import Step
        >>> _rule_compact([], 300)
        ''
    """
    # 单步截 200 字符（_STEP_SUMMARY_CHARS，与 ContextManager.compact 同值）
    lines = _render_history(history, _STEP_SUMMARY_CHARS).split("\n")
    # 空历史渲染为空串、split 后得到 [""]：先剔除保证 pop(0) 只作用于真步
    if lines == [""]:
        return ""
    # 从最老的步丢（头部弹出）：越老的步越可能已被后续步的结论覆盖
    while lines and len("\n".join(lines)) > max_chars:
        lines.pop(0)
    return "\n".join(lines)


class ContextCompressor:
    """执行历史的 LLM 压缩器（带纯规则回退，永不抛错）。

    关键属性：
        _llm: 满足 BaseLLM 协议的客户端（真实 DeepSeek 客户端或测试
            FakeLLM；Protocol 是结构化鸭子类型，不要求显式继承）。
        _settings: 配置对象；摘要字符预算取 settings.agent.
            max_output_chars（单位字符，默认 8000），提示词经
            settings.load_prompt("compact") 加载。

    生命周期：由 AgentRunner.create 构造一次、整个 Run 复用；无跨调用可变
    状态（llm 与 settings 均为外部持有），可重复调用。

    并发与可变状态：compress 是纯读函数（只读 history 与配置）；线程安全
    性等同底层 llm.chat（协议未要求线程安全，本类假定单线程调用）。
    """

    def __init__(self, llm: BaseLLM, settings: Settings) -> None:
        """保存 LLM 客户端与配置。

        Args:
            llm: LLM 客户端（满足 llm/base_llm.BaseLLM 协议）。
            settings: 全量配置对象；摘要预算与提示词均从它读取。

        Returns:
            无（构造器）。

        Raises:
            无。构造期不调 LLM、不读提示词文件（全部延迟到 compress）。

        Side Effects:
            仅写实例属性。

        Example:
            >>> comp = ContextCompressor(fake_llm, settings)  # doctest: +SKIP
        """
        self._llm = llm
        self._settings = settings

    def compress(self, history: list[Step]) -> str:
        """把执行历史压缩成摘要文本；LLM 失败时回退纯规则截断。

        Args:
            history: 轨迹步列表（按步序；空列表直接返回空串，省一次调用）。

        Returns:
            摘要文本：优先取 LLM 输出（硬截到 settings.agent.max_output_chars
            字符内——模型可能无视字数要求，返回值必须有界）；LLM 抛错或
            返回空文本时回退 _rule_compact（与 ContextManager.compact 同
            逻辑的规则截断）。**本方法任何输入下都不抛错**。

        Raises:
            无。LLM 异常全部吞掉走回退（压缩是降级路径，不该打断 Run）。

        Side Effects:
            调用一次外部 LLM API（计费、产生网络 IO）；读 config/prompts/
            compact.txt（缺失时用内置 _PROMPT_FALLBACK）。

        Example:
            >>> summary = comp.compress(steps)  # doctest: +SKIP
        """
        # 空历史无需压缩：直接空串，省一次 LLM 调用与 token 花销
        if not history:
            return ""
        # 摘要字符预算：单位字符，来源 settings.agent.max_output_chars（默认 8000）
        max_chars = self._settings.agent.max_output_chars
        # 进提示词的历史：单步限 _STEP_PROMPT_CHARS（500 字符）防提示词爆预算
        rendered = _render_history(history, _STEP_PROMPT_CHARS)
        # 加载 compact 模板（文件缺失回退内置 §10.4 原文）
        template = self._settings.load_prompt("compact", _PROMPT_FALLBACK)
        # 用 str.replace 而非 str.format：模板正文可能含 JSON 花括号（{{...}}），
        # format 会把它们当占位符炸 KeyError——任务契约明确要求 replace 路线
        prompt = template.replace("{history}", rendered).replace(
            "{max_chars}", str(max_chars)
        )
        try:
            # 纯文本任务（tools=None）：摘要生成不需要工具调用能力
            resp = self._llm.chat([Message(role="user", content=prompt)])
            text = (resp.content or "").strip()
            # 模型偶尔无视字数要求：硬截到预算内，保证返回值有界
            if text:
                return text[:max_chars]
        except Exception:
            # 吞掉一切 LLM 异常（网络/超时/协议/密钥）：压缩是降级路径，
            # 规则回退远好过中断 Run（规格 §14 降级精神；KeyboardInterrupt
            # 是 BaseException 不在此列，仍可中断进程）
            pass
        # 回退：与 ContextManager.compact 同一套纯规则截断逻辑
        return _rule_compact(history, max_chars)
