"""基于 langchain-openai 的主 LLM 实现（DeepSeek / OpenAI 兼容模式）。

架构位置：本模块位于 llm/ 包实现层，上游是 LLMFactory（按 provider 名实例化
本类），下游是 ChatOpenAI（langchain-openai）。provider=deepseek 与 openai
共用本实现，仅 base_url / 密钥环境变量不同（规格 §8.1）。

依赖边界：允许依赖 langchain-openai / langchain-core / core/types.py /
core/settings.py / base_llm.py；禁止依赖 core 编排层与 tools/store。

关键概念：
    - 「消息映射」：本项目 Message 数据类 → LangChain 消息类（System/Human/
      AI/Tool）→ provider 请求体，三层结构逐层转换；工具调用从 AIMessage 的
      additional_kwargs.tool_calls 取出并回填 tool_call_id。
    - 「用量提取」：不同 provider 的 usage 字段位置不一（usage_metadata /
      response_metadata.token_usage），这里做两级回退提取，提取不到按 0 计。
"""

from __future__ import annotations

import json
from typing import Any

from codefix.core.settings import ConfigError, Settings
from codefix.core.types import ChatResponse, Message, ToolCall
from codefix.llm.base_llm import LLMCallError


def _extract_usage(raw_msg: Any) -> dict[str, int]:
    """从 LangChain AIMessage 提取 token 用量（两级回退）。

    Args:
        raw_msg: LangChain AIMessage 实例。

    Returns:
        {"prompt_tokens": int, "completion_tokens": int}；两级回退顺序：
        usage_metadata（langchain 新标准）→ response_metadata.token_usage
        （OpenAI 传统字段）；都没有时全 0（测试 FakeLLM 场景）。
    """
    meta = getattr(raw_msg, "usage_metadata", None)
    if isinstance(meta, dict) and meta.get("input_tokens") is not None:
        return {
            "prompt_tokens": int(meta.get("input_tokens", 0)),
            "completion_tokens": int(meta.get("output_tokens", 0)),
        }
    usage = (getattr(raw_msg, "response_metadata", {}) or {}).get("token_usage") or {}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
    }


def _parse_tool_calls(raw_msg: Any) -> list[ToolCall]:
    """把 AIMessage 的 tool_calls / additional_kwargs 解析回 ToolCall 列表。

    Args:
        raw_msg: LangChain AIMessage。

    Returns:
        ToolCall 列表（id / name / arguments）；arguments JSON 解析失败时降级
        为空 dict 而不是抛错（Guard 层会拦下未知参数，宁可空参被拒也不炸 Run）。
    """
    calls = list(getattr(raw_msg, "tool_calls", None) or [])
    if not calls:
        # 老版 provider 把工具调用放 additional_kwargs["tool_calls"]（OpenAI 原始格式）
        calls = (getattr(raw_msg, "additional_kwargs", {}) or {}).get("tool_calls") or []
    parsed: list[ToolCall] = []
    for item in calls:
        if isinstance(item, dict) and "function" in item:
            # OpenAI 原始格式 {"id","type","function":{"name","arguments"}}
            fname = item["function"].get("name", "")
            raw_args = item["function"].get("arguments", "{}")
        else:
            # LangChain ToolCall 格式 {"id","name","args"}
            fname = item.get("name", "")
            raw_args = item.get("args", {})
        # arguments 可能是 JSON 字符串或已解析 dict，两种都收
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
        else:
            args = dict(raw_args or {})
        parsed.append(ToolCall(id=str(item.get("id", "")), name=fname, arguments=args))
    return parsed


class LangChainLLM:
    """主 LLM 客户端：ChatOpenAI 兼容模式（DeepSeek 默认 / OpenAI 通用）。

    关键属性：
        settings: 全量配置引用（读 llm 节）。
        _model: 内部 ChatOpenAI 实例，as_langchain_model() 直接返回它。

    生命周期：由 LLMFactory.create 构造，进程内复用；无跨调用可变状态。
    """

    def __init__(self, settings: Settings) -> None:
        """按配置构造 ChatOpenAI。

        Args:
            settings: 全量配置（读 llm.provider/model/base_url/api_key 等）。

        Returns:
            无（构造器；内部 ChatOpenAI 随 self 存活）。

        Raises:
            ConfigError: 密钥解析后仍为空——没有密钥的客户端没有任何用途。
        """
        self.settings = settings
        # 延迟导入：让「未装 langchain-openai 的环境」仍可用 openai 回退实现
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:  # pragma: no cover - 环境缺包场景
            raise LLMCallError(
                "langchain-openai 不可用，请改用 provider=openai_native"
            ) from exc

        api_key = settings.resolve_api_key()
        if not api_key:
            raise ConfigError(
                "缺少 LLM API Key：请设置 settings.llm.api_key 或环境变量 "
                "DEEPSEEK_API_KEY / OPENAI_API_KEY"
            )
        base_url = settings.llm.base_url
        # openai provider 且未显式配置 base_url 时回退 OpenAI 官方端点
        if settings.llm.provider == "openai" and base_url == "https://api.deepseek.com":
            base_url = "https://api.openai.com/v1"
        self._model = ChatOpenAI(
            model=settings.llm.model,
            api_key=api_key,
            base_url=base_url,
            temperature=settings.llm.temperature,
            max_tokens=settings.llm.max_tokens,
            # 显式超时：防限流/悬死连接无限等待（实测隐患）；重试语义由
            # 调用层 chat_with_retry 统一持有，SDK 自带重试关闭防叠加
            timeout=settings.llm.timeout_seconds,
            max_retries=0,
        )

    def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """同步对话（规格 §8.1 签名）。

        Args:
            messages: 完整对话历史。
            tools: OpenAI function schema 列表；None = 纯文本决策。
            **kwargs: 临时覆盖（temperature / max_tokens / model）。

        Returns:
            ChatResponse，tool_calls 已回填 id，usage 已提取。

        Raises:
            LLMCallError: 网络 / 鉴权 / 协议错误（重试策略在调用方）。
        """
        lc_messages = [self._to_langchain(m) for m in messages]
        # 临时覆盖项绑定到本次调用，不污染长驻配置
        model_kwargs: dict[str, Any] = {}
        temperature = kwargs.get("temperature", self.settings.llm.temperature)
        max_tokens = kwargs.get("max_tokens", self.settings.llm.max_tokens)
        model_name = kwargs.get("model", self.settings.llm.model)
        model_kwargs["temperature"] = temperature
        model_kwargs["max_tokens"] = max_tokens
        model_kwargs["model"] = model_name
        bound = self._model.bind(**({"tools": tools} if tools else {}), **model_kwargs)
        try:
            raw_msg = bound.invoke(lc_messages)
        except Exception as exc:  # langchain 各版本异常类型不统一，统一收敛为本层异常
            raise LLMCallError(f"LLM 调用失败: {exc}") from exc
        usage = _extract_usage(raw_msg)
        return ChatResponse(
            content=str(getattr(raw_msg, "content", "") or ""),
            tool_calls=_parse_tool_calls(raw_msg),
            model=self.settings.llm.model,
            usage=usage,
            raw=raw_msg,
        )

    def as_langchain_model(self) -> Any:
        """返回内部 ChatOpenAI 实例。

        Returns:
            ChatOpenAI；需要 LangChain 生态（如 LangGraph 内置节点）时使用。

        Args:
            无（返回闭包持有的内部实例）。
        """
        return self._model

    @staticmethod
    def _to_langchain(message: Message) -> Any:
        """把项目 Message 映射为 LangChain 消息对象。

        Args:
            message: 统一消息数据类。

        Returns:
            SystemMessage / HumanMessage / AIMessage / ToolMessage 之一；
            tool_calls 原样放进 AIMessage.additional_kwargs 以兼容旧 provider。
        """
        from langchain_core.messages import (
            AIMessage,
            HumanMessage,
            SystemMessage,
            ToolMessage,
        )

        # 角色分支：每种角色对应 LangChain 一个类，语义一一对应
        if message.role == "system":
            return SystemMessage(content=message.content)
        if message.role == "user":
            return HumanMessage(content=message.content)
        if message.role == "tool":
            return ToolMessage(content=message.content, tool_call_id=message.tool_call_id)
        # assistant（含工具调用请求）
        ai = AIMessage(content=message.content)
        if message.tool_calls:
            ai.additional_kwargs["tool_calls"] = message.tool_calls
        return ai
