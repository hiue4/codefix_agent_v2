"""FakeLLM：脚本化的 LLM Mock（规格 §15「LLM 全部 Mock」）。

架构位置：本模块位于 tests/fixtures/，被 unit/integration/e2e 全部测试 import；
它满足 llm/base_llm.py 的 BaseLLM 协议（结构化鸭子类型，无需继承）。

依赖边界：仅依赖 core/types.py；禁止依赖任何 provider SDK。

关键概念：
    - 「双队列脚本」：带 tools 的调用（decide 阶段）从 tool_script 顺序出队；
      不带 tools 的调用（plan/reflect/supervisor/report）从 json_script 出队。
      两队列独立推进，正好对应「决策」与「结构化输出」两类调用场景。
    - 「用量仿真」：每次调用返回固定 usage（prompt=100/completion=50），
      让预算与分角色账单测试有确定的数字可断言。
"""

from __future__ import annotations

from typing import Any

from codefix.core.types import ChatResponse, Message, ToolCall


class FakeLLM:
    """按脚本回放的假 LLM。

    关键属性：
        tool_script: decide 阶段的出队脚本；每项为 {"name","arguments"} dict
            或 None（表示「无工具调用、只有文本」，触发 report/reflect 路径）。
        json_script: 结构化输出阶段的出队脚本；每项为 JSON 字符串或普通文本
            （非 JSON 文本用于测试解析失败回退）。
        llm_error_at: 设为 N 时第 N 次（1 起）chat 调用抛 LLMCallError
            （测网络错误重试与错误观察路径）。

    生命周期：每个测试用例新建一个实例；队列耗尽后再调用抛 AssertionError
    （测试脚本写错了应当在测试里炸出来，而不是静默通过）。
    """

    def __init__(
        self,
        tool_script: list[dict[str, Any] | None] | None = None,
        json_script: list[str] | None = None,
    ) -> None:
        """初始化脚本队列。

        Args:
            tool_script: decide 脚本（见类 docstring）。
            json_script: 结构化输出脚本（见类 docstring）。
        """
        self.tool_script = list(tool_script or [])
        self.json_script = list(json_script or [])
        self.llm_error_at: int | None = None
        self._call_count = 0
        self.tool_calls_seen: list[list[dict] | None] = []

    def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """按脚本返回下一轮响应（协议签名与真实实现一致）。

        Raises:
            LLMCallError: llm_error_at 命中时（模拟网络失败）。
            AssertionError: 队列耗尽——测试脚本不完整。
        """
        from codefix.llm.base_llm import LLMCallError

        self._call_count += 1
        if self.llm_error_at == self._call_count:
            raise LLMCallError(f"模拟的第 {self._call_count} 次调用失败")
        if tools is not None:
            return self._decide_response(tools)
        return self._json_response()

    def as_langchain_model(self) -> FakeLLM:
        """返回自身（协议满足即可，测试不使用 LangChain 生态）。"""
        return self

    # ── 两个出队分支 ────────────────────────────────────────────────────────

    def _decide_response(self, tools: list[dict]) -> ChatResponse:
        """decide 阶段：从 tool_script 出队构造工具调用响应。"""
        if not self.tool_script:
            raise AssertionError("FakeLLM.tool_script 已耗尽——测试脚本不完整")
        item = self.tool_script.pop(0)
        if item is None:
            # None 脚本项 = 模型只输出文本（触发「无调用 → report/reflect」路径）
            self.tool_calls_seen.append(None)
            return self._response(content="（模型认为已完成，无工具调用）")
        call = ToolCall(
            id=f"call-{len(self.tool_calls_seen)}", name=str(item["name"]),
            arguments=dict(item.get("arguments", {})),
        )
        self.tool_calls_seen.append([dict(item)])
        return self._response(content=f"调用 {call.name}", tool_calls=[call])

    def _json_response(self) -> ChatResponse:
        """结构化输出阶段：从 json_script 出队原文。"""
        if not self.json_script:
            raise AssertionError("FakeLLM.json_script 已耗尽——测试脚本不完整")
        content = self.json_script.pop(0)
        return self._response(content=content)

    @staticmethod
    def _response(content: str, tool_calls: list[ToolCall] | None = None) -> ChatResponse:
        """构造带固定用量的 ChatResponse（预算测试的确定数字来源）。"""
        return ChatResponse(
            content=content,
            tool_calls=tool_calls or [],
            model="fake-llm",
            usage={"prompt_tokens": 100, "completion_tokens": 50},
        )
