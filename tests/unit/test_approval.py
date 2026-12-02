"""Unit：审批门与 interrupt 桥接（规格 §8.9 / §15 审批状态机）。"""

import io

import pytest

from codefix.core.types import ApprovalRequest
from codefix.hitl.approval import (
    AutoApproveGate,
    CLIPromptGate,
    LangGraphApprovalAdapter,
    StoreGate,
)


def _req() -> ApprovalRequest:
    """最小审批单。"""
    return ApprovalRequest(run_id="run-x", step_idx=1, tool="write_file",
                           args={"path": "a.py"})


def test_auto_approve_gate_always_true() -> None:
    """auto 门：恒批准。"""
    assert AutoApproveGate().request(_req()) is True


def test_cli_prompt_gate_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    """终端门：输入 y → 批准。"""
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
    assert CLIPromptGate().request(_req()) is True


def test_cli_prompt_gate_eof_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    """终端门：EOF（空输入流）→ 默认拒绝。"""
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert CLIPromptGate().request(_req()) is False


def test_store_gate_polling_flow() -> None:
    """StoreGate：resolver 返回 None 轮询 → True 批准；超时默认拒绝。"""
    # 轮询两次后批准（模拟外部写回延迟）
    calls = {"n": 0}

    def resolver(req: ApprovalRequest) -> bool | None:
        calls["n"] += 1
        return True if calls["n"] >= 2 else None

    gate = StoreGate(resolver, poll_interval_seconds=0.01, timeout_seconds=5)
    assert gate.request(_req()) is True
    assert calls["n"] == 2


def test_store_gate_timeout_rejects() -> None:
    """StoreGate：一直无决策 → 超时默认拒绝。"""
    gate = StoreGate(lambda req: None, poll_interval_seconds=0.01, timeout_seconds=0.05)
    assert gate.request(_req()) is False


def test_adapter_payload_and_parse_resume() -> None:
    """LangGraphApprovalAdapter：payload 含审批单四字段；resume 值解析。"""
    adapter = LangGraphApprovalAdapter()
    payload = adapter.build_interrupt_payload(_req())
    assert payload["run_id"] == "run-x" and payload["tool"] == "write_file"
    # 真/假值的收敛规则
    assert adapter.parse_resume(True) is True
    assert adapter.parse_resume("approved") is True
    assert adapter.parse_resume("yes") is True
    assert adapter.parse_resume(False) is False
    assert adapter.parse_resume("no") is False
    assert adapter.parse_resume(None) is False
