"""Unit：数据模型契约测试（规格 §7 / §15）。"""

from codefix.core.types import (
    ChatResponse,
    Plan,
    RunResult,
    Task,
    ToolResult,
    Usage,
    new_id,
)


def test_new_id_prefix_and_length() -> None:
    """new_id：12 位十六进制 + 可选前缀。"""
    raw = new_id()
    assert len(raw) == 12 and int(raw, 16) >= 0
    prefixed = new_id("run-")
    assert prefixed.startswith("run-") and len(prefixed) == 16


def test_tool_result_observation_error_prefix() -> None:
    """to_observation：失败时带 [ERROR] 前缀（规格 §7.2）。"""
    ok_result = ToolResult(ok=True, output="done")
    assert ok_result.to_observation() == "done"
    bad_result = ToolResult(ok=False, error="boom")
    assert bad_result.to_observation().startswith("[ERROR] boom")


def test_task_to_prompt_blocks() -> None:
    """to_prompt：任务信息渲染（仓库改述为工作目录，不泄漏绝对路径）。"""
    task = Task(
        repo_path="/abs/secret/path", test_command="pytest",
        description="desc", task_id="t1",
    )
    text = task.to_prompt()
    assert "pytest" in text and "desc" in text and "t1" in text
    # 绝对路径不进提示词（防模型把它拼进工具参数），改述为挂载说明
    assert "/abs/secret/path" not in text
    assert "当前工作目录" in text


def test_plan_to_text_numbered() -> None:
    """to_text：编号计划文本。"""
    plan = Plan(steps=["a", "b"], rationale="why")
    text = plan.to_text()
    assert "1. a" in text and "2. b" in text and "why" in text


def test_usage_add_tokens_and_total() -> None:
    """Usage：token 累加与 total_tokens 属性。"""
    usage = Usage()
    usage.add_tokens(100, 50, steps=0).add_tokens(10, 5, steps=1)
    assert usage.prompt_tokens == 110
    assert usage.completion_tokens == 55
    assert usage.total_tokens == 165
    assert usage.steps == 1


def test_chat_response_token_properties() -> None:
    """ChatResponse：usage 缺失时 token 属性为 0。"""
    empty = ChatResponse()
    assert empty.prompt_tokens == 0 and empty.completion_tokens == 0
    full = ChatResponse(usage={"prompt_tokens": 3, "completion_tokens": 4})
    assert full.total_tokens == 7


def test_run_result_to_dict_roundtrip() -> None:
    """RunResult：序列化含 usage_by_agent 与 patches。"""
    result = RunResult(
        run_id="run-x", status="DONE", success=True, steps=3,
        prompt_tokens=10, completion_tokens=5, cost_usd=0.001, duration_ms=9,
        patches=[{"file": "a.py", "diff": "+x"}],
        usage_by_agent={"locator": {"steps": 2}},
    )
    data = result.to_dict()
    assert data["patches"][0]["file"] == "a.py"
    assert data["usage_by_agent"]["locator"]["steps"] == 2
