"""Unit：评估指标与失败分类（规格 §11.4 / §15「指标计算」）。"""

from types import SimpleNamespace

from eval.metrics import EvalReport, classify_failure


def _result(
    status: str = "FAILED", success: bool = False, patches: list | None = None
) -> SimpleNamespace:
    """构造 classify_failure 可消费的最小结果对象。"""
    return SimpleNamespace(status=status, success=success, patches=patches or [], steps=1)


def _steps(tools: list[tuple[str, bool]]) -> list[dict]:
    """构造 steps 表形状的行列表 [(tool, ok), ...]。"""
    return [{"tool": t, "ok": ok} for t, ok in tools]


def test_classify_budget_exceeded() -> None:
    """预算耗尽优先于一切分类。"""
    steps = _steps([("read_file", True), ("run_tests", False)])
    assert classify_failure(_result("BUDGET_EXCEEDED"), {}, steps) == "budget_exceeded"
    assert classify_failure(_result("TIMEOUT"), {}, steps) == "budget_exceeded"


def test_classify_no_progress() -> None:
    """没有任何工具步 → no_progress。"""
    assert classify_failure(_result(), {}, _steps([])) == "no_progress"


def test_classify_tool_error() -> None:
    """有失败工具步且从未见测试通过 → tool_error。"""
    steps = _steps([("apply_patch", False), ("read_file", True)])
    assert classify_failure(_result(), {}, steps) == "tool_error"


def test_classify_wrong_file() -> None:
    """补丁未触及 expected_files → wrong_file。"""
    steps = _steps([("run_tests", True), ("apply_patch", True)])
    result = _result(patches=[{"file": "unrelated.py", "diff": "x"}])
    task = {"expected_files": ["calc.py"]}
    assert classify_failure(result, task, steps) == "wrong_file"


def test_classify_test_still_failing() -> None:
    """兜底：动了预期文件、跑过测试，但终态仍失败。"""
    steps = _steps([("apply_patch", True), ("run_tests", False)])
    result = _result(patches=[{"file": "calc.py", "diff": "x"}])
    task = {"expected_files": ["calc.py"]}
    assert classify_failure(result, task, steps) == "test_still_failing"


def test_report_markdown_contains_four_mode_table() -> None:
    """AC18：markdown 报告必含四模式对比表。"""
    report = EvalReport(
        total=3, passed=2, pass_at_1=2 / 3, mode="react plan_execute multiagent",
        baseline={"pass_at_1": 1 / 3, "avg_steps": 1.0, "avg_tokens": 100.0,
                  "avg_cost_usd": 0.001, "avg_duration_ms": 50.0},
        modes={
            "react": {"pass_at_1": 2 / 3, "avg_steps": 4.0, "avg_tokens": 900.0,
                      "avg_cost_usd": 0.01, "avg_duration_ms": 8000.0},
            "plan_execute": {"pass_at_1": 2 / 3, "avg_steps": 5.0, "avg_tokens": 1100.0,
                             "avg_cost_usd": 0.02, "avg_duration_ms": 9000.0},
            "multiagent": {"pass_at_1": 1.0, "avg_steps": 8.0, "avg_tokens": 2000.0,
                           "avg_cost_usd": 0.04, "avg_duration_ms": 15000.0},
        },
        failures=[{"task_id": "t009", "mode": "react", "category": "wrong_file",
                   "run_id": "run-x"}],
    )
    text = report.to_markdown()
    # 四列对比表逐模式在场
    for name in ("single_shot", "react", "plan_execute", "multiagent"):
        assert f"| {name} |" in text
    assert "wrong_file" in text  # 失败分类明细
    # 机读 dict 往返
    data = report.to_dict()
    assert data["modes"]["multiagent"]["pass_at_1"] == 1.0
