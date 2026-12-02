"""需要真实 LLM API 的用例（标记 llm，默认被 -m "not llm" 跳过）。

架构位置：本目录是「真实 API 冒烟」专区；CI 常规门禁只跑 -m "not llm"，
本目录用例仅在显式 -m llm 且配置了 DEEPSEEK_API_KEY 时执行。

依赖边界：依赖 codefix 包与真实网络；禁止被其它测试 import。
"""

from __future__ import annotations

import os

import pytest

from codefix.core.settings import load_settings

pytestmark = pytest.mark.llm


@pytest.mark.skipif(
    not os.environ.get("DEEPSEEK_API_KEY"), reason="未设置 DEEPSEEK_API_KEY"
)
def test_deepseek_chat_smoke() -> None:
    """真实 DeepSeek API 冒烟：一次纯文本对话返回非空内容。"""
    from codefix.core.types import Message
    from codefix.llm.llm_factory import LLMFactory

    settings = load_settings(None)
    llm = LLMFactory.create(settings)
    response = llm.chat([Message(role="user", content="回复两个字：收到")])
    assert response.content.strip()
    assert response.model


@pytest.mark.skipif(
    not os.environ.get("DEEPSEEK_API_KEY"), reason="未设置 DEEPSEEK_API_KEY"
)
def test_deepseek_tool_call_smoke() -> None:
    """真实 DeepSeek API 冒烟：工具调用解析正确回填 tool_call_id。"""
    from codefix.core.types import Message
    from codefix.llm.llm_factory import LLMFactory

    settings = load_settings(None)
    llm = LLMFactory.create(settings)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "echo",
                "description": "原样回显文本",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            },
        }
    ]
    response = llm.chat(
        [Message(role="user", content="调用 echo 工具，text 参数填 hello")], tools=tools
    )
    assert response.tool_calls, "DeepSeek 应返回工具调用"
    call = response.tool_calls[0]
    assert call.name == "echo" and call.id and "hello" in str(call.arguments)
