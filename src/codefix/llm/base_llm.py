"""LLM 抽象协议与统一异常（规格 §8.1）。

架构位置：本模块是 llm/ 包的契约锚点，被所有需要 LLM 的上层模块 import；
LangChainLLM（主实现）与 OpenAINativeLLM（回退实现）都满足本协议。

依赖边界：仅依赖标准库 typing 与 core/types.py；禁止依赖任何 provider SDK。

关键概念：
    - 「Protocol（结构化鸭子类型）」：不要求显式继承，测试用 FakeLLM 只要
      实现同名方法即被视为 BaseLLM，这让全部单测可以零 SDK 依赖运行。
    - 「LLMCallError 不静默」：网络失败/协议错误一律抛本异常，由调用方决定
      重试（指数退避 ≤2 次）或转错误观察，本层永不吞错。
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from codefix.core.types import ChatResponse, Message


class LLMCallError(Exception):
    """LLM 调用失败（网络 / 协议 / 密钥错误）。

    调用方（core/nodes.py 等）捕获后做指数退避重试 ≤2 次，仍失败转错误
    Observation，不中断 Run（规格 §14）。
    """


@runtime_checkable
class BaseLLM(Protocol):
    """LLM 客户端统一协议——业务代码只依赖本协议，provider 可随时切换。

    生命周期：由 LLMFactory.create 按 Settings 构造，进程内通常单例复用；
    实现应当线程安全（无跨调用可变状态）。
    """

    def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """同步对话。

        Args:
            messages: 完整对话历史（system/user/assistant/tool 四种角色）。
            tools: OpenAI function-calling schema 列表（None = 纯文本决策，
                supervisor 与 Planner/Reflector 都走这条路）。
            **kwargs: 临时覆盖项（temperature / max_tokens / 模型名等）。

        Returns:
            ChatResponse：content + tool_calls（已正确回填 tool_call_id）+
            usage（prompt_tokens / completion_tokens）。

        Raises:
            LLMCallError: 网络、鉴权或协议错误——本层不吞错不重试。
        """
        ...  # pragma: no cover - Protocol 存根

    def as_langchain_model(self) -> Any:
        """返回底层 LangChain BaseChatModel 实例（需要 LangChain 生态时用）。

        Returns:
            ChatOpenAI 等实例；纯回退实现可返回自身包装对象。

        Args:
            无（协议存根；由各实现定义）。
        """
        ...  # pragma: no cover - Protocol 存根
