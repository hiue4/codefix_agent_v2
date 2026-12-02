"""Unit：结构化输出解析助手（规格 §10.6 / §15）。"""


from codefix.core.parsing import (
    call_json,
    extract_json_block,
    parse_json_object,
)
from codefix.core.types import Message
from tests.fixtures.llm import FakeLLM


def test_extract_json_block_plain() -> None:
    """纯净 JSON 直接命中。"""
    assert extract_json_block('{"a": 1}') == '{"a": 1}'


def test_extract_json_block_with_fences_and_prose() -> None:
    """markdown 围栏 + 前后解释文字中挖出对象。"""
    text = '好的，结果如下：\n```json\n{"steps": ["a"]}\n```\n以上。'
    assert extract_json_block(text) == '{"steps": ["a"]}'


def test_extract_json_block_nested_and_braces_in_string() -> None:
    """嵌套对象与字符串内花括号都能正确配平。"""
    text = 'x {"outer": {"inner": "has } brace"}, "n": 2} y'
    assert extract_json_block(text) == '{"outer": {"inner": "has } brace"}, "n": 2}'


def test_parse_json_object_none_cases() -> None:
    """无对象 / 坏 JSON / 顶层非对象 → None（调用方走回退）。"""
    assert parse_json_object("没有任何 JSON") is None
    assert parse_json_object('{"broken": ') is None
    assert parse_json_object('["not", "object"]') is None


def test_call_json_parses_first_try() -> None:
    """首轮即合法 JSON：返回 dict 且不消耗重试。"""
    llm = FakeLLM(json_script=['{"ok": true}'])
    parsed, response = call_json(llm, [Message(role="user", content="go")])
    assert parsed == {"ok": True}
    assert response is not None


def test_call_json_retries_once_then_falls_back() -> None:
    """首轮垃圾 → 附提示重试一次 → 再垃圾返回 None（§10.6 统一策略）。"""
    llm = FakeLLM(json_script=["抱歉我写不出来", "还是写不出来"])
    parsed, response = call_json(llm, [Message(role="user", content="go")])
    assert parsed is None
    # 重试确实发生：两个脚本项都被消耗，且响应保留（token 已花）
    assert response is not None
    assert llm.json_script == []


def test_call_json_retry_success() -> None:
    """首轮失败、重试成功：返回重试轮的 dict。"""
    llm = FakeLLM(json_script=["garbage", '{"steps": ["s1"]}'])
    parsed, _ = call_json(llm, [Message(role="user", content="go")])
    assert parsed == {"steps": ["s1"]}
