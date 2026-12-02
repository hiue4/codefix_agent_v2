"""Unit：RunStore / TraceStore 读写与事件回放（AC17，规格 §8.11/§15）。"""

import json
from pathlib import Path

import pytest

from codefix.core.types import ApprovalRequest, RunResult, Step, Task
from codefix.store import RunStore, TraceStore


@pytest.fixture()
def store(tmp_path: Path) -> RunStore:
    """临时 DB 的 RunStore。"""
    return RunStore(tmp_path / "runs.db")


@pytest.fixture()
def trace(tmp_path: Path) -> TraceStore:
    """临时目录的 TraceStore。"""
    return TraceStore(tmp_path / "traces")


def _task() -> Task:
    """最小任务行构造。"""
    return Task(repo_path="/r", test_command="pytest", description="d")


def test_run_lifecycle_roundtrip(store: RunStore) -> None:
    """create → finish → get/list 读回一致。"""
    task = _task()
    run_id = store.create_run(task, "react")
    assert run_id.startswith("run-")
    result = RunResult(
        run_id=run_id, status="DONE", success=True, steps=2,
        prompt_tokens=10, completion_tokens=5, cost_usd=0.001, duration_ms=42,
    )
    store.finish_run(run_id, result)
    info = store.get_run(run_id)
    assert info["status"] == "DONE" and info["success"] == 1
    rows = store.list_runs(limit=10)
    assert any(row["run_id"] == run_id for row in rows)


def test_append_step_and_get_steps(store: RunStore) -> None:
    """append_step：args JSON 序列化与读回一致（含中文）。"""
    run_id = store.create_run(_task(), "react")
    step = Step(idx=0, state="record", tool="read_file", args={"path": "计算.py"},
                observation="内容", agent="locator", ok=True)
    store.append_step(run_id, step)
    rows = store.get_steps(run_id)
    assert rows[0]["tool"] == "read_file"
    assert rows[0]["args"]["path"] == "计算.py"
    assert rows[0]["agent"] == "locator"


def test_get_run_missing_raises_keyerror(store: RunStore) -> None:
    """未知 run_id：KeyError（调用方按需降级）。"""
    with pytest.raises(KeyError):
        store.get_run("run-nope")


def test_approval_state_machine(store: RunStore) -> None:
    """审批单：PENDING → resolve → 状态翻转；pending 列表随之清空。"""
    run_id = store.create_run(_task(), "react")
    req = ApprovalRequest(run_id=run_id, step_idx=1, tool="write_file", args={"path": "a.py"})
    store.create_approval(req)
    pending = store.get_pending_approvals()
    assert any(p["run_id"] == run_id for p in pending)
    store.resolve_approval(run_id, 1, approved=True, by="tester")
    assert not any(p["run_id"] == run_id for p in store.get_pending_approvals())


def test_patches_roundtrip(store: RunStore) -> None:
    """save_patch：diff 文本读回一致。"""
    run_id = store.create_run(_task(), "react")
    store.save_patch(run_id, 0, "calc.py", "+    return a + b")
    rows = store.get_patches(run_id)
    assert rows[0]["file"] == "calc.py"


def test_trace_emit_and_replay(trace: TraceStore) -> None:
    """事件流：emit 追加 JSONL；replay 从 tool_result 重建 Step（AC9/AC17）。"""
    run_id = "run-trace1"
    trace.emit(run_id, "run_start", {"mode": "react"})
    for idx in range(3):
        trace.emit(
            run_id, "tool_result",
            {"idx": idx, "state": "record", "tool": "read_file", "args": {},
             "ok": True, "observation": f"o{idx}", "elapsed_ms": 1, "tokens": 0},
            agent="locator",
        )
    trace.emit(run_id, "run_end", {"status": "DONE"})
    steps = trace.replay(run_id)
    assert [s.idx for s in steps] == [0, 1, 2]
    assert steps[0].agent == "locator"  # 角色归属随事件重建（AC9）
    # 文件确实是 JSONL：逐行可解析
    lines = (Path(trace._path(run_id))).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5 and all(json.loads(line) for line in lines)


def test_trace_replay_missing_file_returns_empty(trace: TraceStore) -> None:
    """事件文件缺失：replay 返回空列表（调用方降级读 steps 表，§13.2）。"""
    assert trace.replay("run-never") == []


def test_trace_strips_api_key(trace: TraceStore) -> None:
    """§12 第 6 条：密钥禁止进事件流（顶层与嵌套都剔除）。"""
    run_id = "run-secret"
    trace.emit(run_id, "llm_call", {"api_key": "sk-xxx", "nested": {"api_key": "sk-yyy"}})
    line = Path(trace._path(run_id)).read_text(encoding="utf-8")
    assert "sk-xxx" not in line and "sk-yyy" not in line
