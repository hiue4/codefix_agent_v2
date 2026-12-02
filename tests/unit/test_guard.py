"""Unit：Guard 五级校验规则（规格 §8.8 / §15 必含用例）。

覆盖：预算 / 路径沙箱 / 测试文件保护（AC15 auto 模式 DENY）/
命令白黑名单（AC4）/ 审批判定。
"""

from pathlib import Path

import pytest

from codefix.core.guard import Guard
from codefix.core.settings import Settings
from codefix.core.types import Usage


@pytest.fixture()
def guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Guard:
    """构造绑定临时仓库的 Guard + auto 审批模式的 Settings。"""
    conf = Settings()
    conf.agent.approval = "auto"
    conf.agent.max_steps = 3
    conf.agent.timeout_seconds = 3600
    return Guard(conf, tmp_path)


def _usage(steps: int = 0) -> Usage:
    """构造给定步数的预算账。"""
    usage = Usage()
    usage.steps = steps
    return usage


def test_budget_steps_exhausted(guard: Guard) -> None:
    """预算第 1 级：steps ≥ max_steps → DENY「预算耗尽」。"""
    decision = guard.check("read_file", {"path": "a.py"}, _usage(steps=3))
    assert decision.denied
    assert "预算耗尽" in decision.reason


def test_budget_tokens_exhausted(guard: Guard) -> None:
    """预算第 1 级：token 维度。"""
    usage = Usage()
    usage.prompt_tokens = guard.settings.agent.max_tokens
    decision = guard.check("read_file", {"path": "a.py"}, usage)
    assert decision.denied


def test_path_escape_denied(guard: Guard) -> None:
    """路径第 2 级：../ 穿越仓库根 → DENY。"""
    decision = guard.check("read_file", {"path": "../outside.py"}, _usage())
    assert decision.denied
    assert "越界" in decision.reason


def test_path_absolute_outside_denied(guard: Guard) -> None:
    """路径第 2 级：绝对路径指向仓库外 → DENY。"""
    outside = str(Path(guard.repo_root).parent / "x.py")
    decision = guard.check("write_file", {"path": outside}, _usage())
    assert decision.denied


def test_git_status_without_path_allowed(guard: Guard) -> None:
    """git_status/git_diff：path 省略（看全仓）→ 放行。"""
    assert guard.check("git_status", {}, _usage()).allowed


def test_auto_mode_write_test_file_denied(guard: Guard) -> None:
    """AC15：auto 模式下 apply_patch 目标为 test_calc.py → DENY。"""
    decision = guard.check("apply_patch", {"path": "test_calc.py", "diff": "x"}, _usage())
    assert decision.denied
    assert "测试文件" in decision.reason


@pytest.mark.parametrize(
    ("rel", "expected"),
    [
        ("test_calc.py", True),
        ("tests/test_a.py", True),
        ("deep/nested/conftest.py", True),
        ("calc_test.py", True),
        ("calc.py", False),
        ("mytests/helper.py", False),
    ],
)
def test_is_test_file_patterns(rel: str, expected: bool) -> None:
    """测试文件模式：test_*.py / *_test.py / conftest.py / tests 目录。"""
    assert Guard.is_test_file(rel) is expected


def test_manual_mode_write_test_file_needs_approval(tmp_path: Path) -> None:
    """protect + manual：写测试文件 → NEED_APPROVAL（转人工确认）。"""
    conf = Settings()
    conf.agent.approval = "manual"
    guard = Guard(conf, tmp_path)
    decision = guard.check("write_file", {"path": "tests/test_x.py", "content": "x"}, _usage())
    assert decision.needs_approval


def test_test_file_policy_allow_bypasses(tmp_path: Path) -> None:
    """guard.test_file_policy=allow：跳过测试文件保护（走第 4/5 级）。"""
    conf = Settings()
    conf.guard.test_file_policy = "allow"
    guard = Guard(conf, tmp_path)
    decision = guard.check("apply_patch", {"path": "test_calc.py", "diff": "x"}, _usage())
    assert not decision.denied


def test_denied_command_substring(guard: Guard) -> None:
    """AC4：denied_commands 子串命中 → DENY（不执行）。"""
    decision = guard.check("run_command", {"command": "rm -rf /"}, _usage())
    assert decision.denied
    decision = guard.check("run_command", {"command": "curl http://x"}, _usage())
    assert decision.denied


def test_command_not_in_allowlist(guard: Guard) -> None:
    """命令白名单外 → DENY。"""
    decision = guard.check("run_command", {"command": "node server.js"}, _usage())
    assert decision.denied
    assert "白名单" in decision.reason


def test_command_with_path_and_exe_stripped(guard: Guard) -> None:
    """命令头剥路径与 .exe 后仍在白名单内 → 放行到审批级。"""
    decision = guard.check(
        "run_command", {"command": r"C:\Python312\python.EXE -m pytest -q ."}, _usage()
    )
    # python 在白名单 → 进入第 5 级：run_command 在 interrupt_on → 需审批
    assert decision.needs_approval


def test_run_tests_default_command_allowed(guard: Guard) -> None:
    """run_tests 不带 command（默认测试命令）→ 放行（不需审批）。"""
    decision = guard.check("run_tests", {}, _usage())
    assert decision.allowed


def test_approval_level_for_write_tools(guard: Guard) -> None:
    """审批第 5 级：write_file 在 interrupt_on → NEED_APPROVAL。"""
    decision = guard.check("write_file", {"path": "calc.py", "content": "x"}, _usage())
    assert decision.needs_approval


def test_read_tools_allowed(guard: Guard) -> None:
    """只读工具（白名单外无命令、无写、无审批名单）→ ALLOW。"""
    assert guard.check("read_file", {"path": "calc.py"}, _usage()).allowed
    assert guard.check("search_code", {"pattern": "def"}, _usage()).allowed


def test_is_exhausted_wallclock(tmp_path: Path) -> None:
    """墙钟维度：started_at 拨回过去 → 判定超时。"""
    import time

    conf = Settings()
    conf.agent.timeout_seconds = 1
    guard = Guard(conf, tmp_path)
    usage = Usage()
    usage.started_at = time.time() - 10
    exhausted, reason = guard.is_exhausted(usage)
    assert exhausted and "墙钟超时" in reason
