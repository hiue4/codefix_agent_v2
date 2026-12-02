"""结构化输出解析与 LLM 调用重试助手（规格 §8.7 / §10.6 / §14）。

架构位置：本模块位于 core/ 基础设施层，上游是 Planner / Reflector /
supervisor / report 等一切「需要 LLM 输出结构化 JSON」的模块；下游是
BaseLLM 协议（经依赖注入，不 import 具体 provider）。

依赖边界：允许依赖 core/types.py 与 llm/base_llm.py 的协议类型；
禁止依赖具体 LLM 实现模块（llm/langchain_llm.py 等）。

关键概念：
    - 「受限 JSON」：本项目所有结构化输出（计划 / 反思 / 派活决策 / 角色报告）
      都是「LLM 输出一个 JSON 对象」的契约；模型可能画蛇添足（markdown 围栏、
      前后解释文字），extract_json_block 负责从噪音里挖出第一个平衡的 {...}。
    - 「解析失败重试一次再回退」：§10.6 的统一降级策略——重试时附上失败提示；
      再失败调用方按各模块的内置规则回退（本模块返回 None 表示「请走回退」）。
"""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any

from codefix.core.types import ChatResponse, Message

if TYPE_CHECKING:  # 仅类型注解用；运行时靠鸭子类型（FakeLLM 也满足协议）
    from codefix.llm.base_llm import BaseLLM

_RETRY_BACKOFF_BASE_SECONDS = 1.0  # 指数退避基数（秒）：1s → 2s 两轮重试
_MAX_LLM_RETRIES = 2  # LLM 调用级重试上限（规格 §14：指数退避 ≤2 次）
_PARSE_RETRY_NOTE = "上次输出无法解析，请严格输出 JSON（不要任何额外文字或代码围栏）"


def extract_json_block(text: str) -> str | None:
    """从模型输出文本中挖出第一个括号平衡的 JSON 对象原文。

    Args:
        text: LLM 原始输出（可能含 ```json 围栏、前后解释文字）。

    Returns:
        JSON 对象的原文子串；找不到平衡块时 None。
        平衡算法忽略字符串字面量内部的括号，因此能容忍嵌套 JSON。
    """
    if not text:
        return None
    start = -1
    depth = 0
    in_string = False
    escape = False
    # 单遍扫描：找 '{' 开头，逐字符计数括号深度，字符串字面量内不计数
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                # 深度归零即找到一个完整对象，立即返回（只取第一个）
                if depth == 0 and start >= 0:
                    return text[start : i + 1]
    return None


def parse_json_object(text: str) -> dict[str, Any] | None:
    """把模型输出解析为 dict（先挖块再 json.loads）。

    Args:
        text: LLM 原始输出。

    Returns:
        解析成功且顶层是对象时返回 dict；否则 None（调用方走回退策略）。
    """
    block = extract_json_block(text)
    if block is None:
        return None
    try:
        obj = json.loads(block)
    except json.JSONDecodeError:
        # 吞掉：解析失败属于预期内的降级路径，由调用方按 §10.6 回退
        return None
    return obj if isinstance(obj, dict) else None


def chat_with_retry(
    llm: BaseLLM,
    messages: list[Message],
    tools: list[dict] | None = None,
) -> ChatResponse:
    """带指数退避的 LLM 调用（网络/协议错误重试 ≤2 次，规格 §14）。

    Args:
        llm: 满足 BaseLLM 协议的客户端。
        messages: 完整对话历史。
        tools: 工具 schema（可选）。

    Returns:
        成功的 ChatResponse。

    Raises:
        LLMCallError: 重试耗尽仍失败——调用方转错误 Observation，不中断 Run。

    Side Effects:
        失败间 sleep 1s / 2s（指数退避）。
    """
    from codefix.llm.base_llm import LLMCallError  # 延迟导入避免模块环

    last_error: Exception | None = None
    # 重试循环：最多 1 次原始调用 + _MAX_LLM_RETRIES 次重试
    for attempt in range(_MAX_LLM_RETRIES + 1):
        try:
            return llm.chat(messages, tools=tools)
        except LLMCallError as exc:
            last_error = exc
            # 还有重试余额才退避等待，最后一次失败直接抛
            if attempt < _MAX_LLM_RETRIES:
                time.sleep(_RETRY_BACKOFF_BASE_SECONDS * (2**attempt))
    raise last_error  # type: ignore[misc]


def call_json(
    llm: BaseLLM,
    messages: list[Message],
    tools: list[dict] | None = None,
) -> tuple[dict[str, Any] | None, ChatResponse | None]:
    """调 LLM 拿结构化 JSON：解析失败附提示重试一次，再失败返回 None。

    Args:
        llm: 满足 BaseLLM 协议的客户端。
        messages: 首轮消息历史（重试时在其尾部追加失败提示）。
        tools: 工具 schema（结构化输出场景通常 None）。

    Returns:
        (解析出的 dict, 最后一次 ChatResponse)；解析彻底失败时 dict 为 None
        ——调用方按 §10.6 内置规则回退。response 供上层记账 token 用量，
        即使解析失败也返回（LLM 调用的钱已经花了）。

    Raises:
        LLMCallError: 调用层重试耗尽——调用方转错误 Observation。
    """
    response = chat_with_retry(llm, messages, tools=tools)
    parsed = parse_json_object(response.content)
    if parsed is not None:
        return parsed, response
    # 第一次解析失败：附失败提示重试一次（§10.6 统一策略）
    retry_messages = [*messages, Message(role="user", content=_PARSE_RETRY_NOTE)]
    response = chat_with_retry(llm, retry_messages, tools=tools)
    parsed = parse_json_object(response.content)
    return parsed, response
