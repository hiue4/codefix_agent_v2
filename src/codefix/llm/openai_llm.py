"""原生 OpenAI SDK 回退实现（provider=openai_native，规格 §8.1）。

架构位置：本模块位于 llm/ 包实现层，是 langchain-openai 不可用时的 Plan B；
上游是 LLMFactory（按 provider 名实例化），下游是 openai SDK（若其同样不可
用，则用 httpx 直调 OpenAI 兼容端点）。

依赖边界：允许依赖 openai SDK 或 httpx、core/types.py、core/settings.py、
base_llm.py；禁止依赖编排层。

关键概念：
    - 「无 LangChain 环境也能跑」：本实现不 import 任何 langchain 包，纯
      dict 进 dict 出，让最小安装环境（只有 httpx）也能完成对话。
    - 「usage 提取」：OpenAI 兼容端点的用量在响应体 usage 字段
      （prompt_tokens / completion_tokens），字段名与 LangChain 层不同但语义相同。
"""

from __future__ import annotations

import json
from typing import Any

from codefix.core.settings import ConfigError, Settings
from codefix.core.types import ChatResponse, Message, ToolCall
from codefix.llm.base_llm import LLMCallError

_DEFAULT_TIMEOUT_SECONDS = 120  # 单次 HTTP 超时兜底默认（settings.llm.timeout_seconds 缺省时）


class OpenAINativeLLM:
    """原生 OpenAI SDK / httpx 直调的回退 LLM 客户端。

    关键属性：
        settings: 全量配置引用。
        _base_url / _api_key / _model: 从 settings 解析后的实际端点参数。

    生命周期：由 LLMFactory.create 构造；无跨调用可变状态，线程安全。
    """

    def __init__(self, settings: Settings) -> None:
        """解析端点与密钥。

        Args:
            settings: 全量配置。

        Raises:
            ConfigError: 密钥为空——与主实现一致，缺密钥直接报配置错误。

        Returns:
            无（构造器）。
        """
        self.settings = settings
        api_key = settings.resolve_api_key()
        if not api_key:
            raise ConfigError("缺少 LLM API Key（openai_native 回退实现）")
        self._api_key = api_key
        base_url = settings.llm.base_url
        # openai provider 未显式改 base_url 时回退 OpenAI 官方端点
        if settings.llm.provider == "openai" and base_url == "https://api.deepseek.com":
            base_url = "https://api.openai.com/v1"
        self._base_url = base_url.rstrip("/")
        self._model = settings.llm.model
        # 超时跟配置走（防限流/悬死连接无限等待）
        self._timeout_seconds = settings.llm.timeout_seconds or _DEFAULT_TIMEOUT_SECONDS

    def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """同步对话（原生实现）。

        Args:
            messages: 完整对话历史。
            tools: OpenAI function schema 列表；None = 纯文本决策。
            **kwargs: 临时覆盖（temperature / max_tokens / model）。

        Returns:
            ChatResponse，结构与主实现完全一致。

        Raises:
            LLMCallError: SDK 导入失败 / HTTP 失败 / 响应体非法。
        """
        payload: dict[str, Any] = {
            "model": kwargs.get("model", self._model),
            "messages": [self._to_openai(m) for m in messages],
            "temperature": kwargs.get("temperature", self.settings.llm.temperature),
            "max_tokens": kwargs.get("max_tokens", self.settings.llm.max_tokens),
        }
        if tools:
            payload["tools"] = tools
        body = self._post(payload)
        choice = (body.get("choices") or [{}])[0]
        raw_msg = choice.get("message", {}) or {}
        usage = body.get("usage", {}) or {}
        return ChatResponse(
            content=str(raw_msg.get("content", "") or ""),
            tool_calls=self._parse_tool_calls(raw_msg),
            model=payload["model"],
            usage={
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            },
            raw=body,
        )

    def as_langchain_model(self) -> OpenAINativeLLM:
        """回退实现无 LangChain 模型可给，返回自身（协议满足即可）。

        Returns:
            self；调用方只把它当可 chat 的对象使用，不会传给 LangChain 生态。

        Args:
            无（协议满足）。
        """
        return self

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """把请求体发到 /chat/completions 并返回响应 dict。

        Args:
            payload: 已组装的 OpenAI 请求体。

        Returns:
            响应 JSON dict。

        Raises:
            LLMCallError: HTTP 非 2xx 或响应体不是 JSON。
        """
        try:
            # 首选官方 SDK（连接池/重试更成熟），未安装时 httpx 直调
            try:
                import openai  # noqa: PLC0415 - 延迟导入保证最小环境可跑
            except ImportError:
                openai = None  # type: ignore[assignment]

            if openai is not None:
                client = openai.OpenAI(
                    api_key=self._api_key,
                    base_url=self._base_url,
                    timeout=self._timeout_seconds,
                )
                resp = client.chat.completions.create(**payload)
                return resp.model_dump()
            import httpx

            resp = httpx.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=self._timeout_seconds,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            # 统一收敛：SDK 与 httpx 的异常类型各异，上层只认 LLMCallError
            raise LLMCallError(f"LLM 调用失败（native）: {exc}") from exc

    @staticmethod
    def _to_openai(message: Message) -> dict[str, Any]:
        """把项目 Message 映射为 OpenAI 请求体消息格式。

        Args:
            message: 统一消息数据类。

        Returns:
            OpenAI 消息 dict；assistant 的 tool_calls 原样透传（格式已一致）。
        """
        item: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.role == "tool":
            item["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            item["tool_calls"] = message.tool_calls
        return item

    @staticmethod
    def _parse_tool_calls(raw_msg: dict[str, Any]) -> list[ToolCall]:
        """解析响应消息里的 tool_calls 字段。

        Args:
            raw_msg: OpenAI 响应的 message dict。

        Returns:
            ToolCall 列表；arguments JSON 解析失败降级空 dict（同主实现策略）。
        """
        parsed: list[ToolCall] = []
        for item in raw_msg.get("tool_calls") or []:
            fn = item.get("function", {})
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except json.JSONDecodeError:
                args = {}
            parsed.append(
                ToolCall(id=str(item.get("id", "")), name=fn.get("name", ""), arguments=args)
            )
        return parsed
