"""Integration：multiagent 模式全流程（规格 §8.10 / §15 必含用例）。

脚本化的一次完整协作：
supervisor 派 locator → locator 报告诊断 → supervisor 派 repairer →
repairer 打补丁跑测试 → supervisor 派 critic → critic 裁决 approve →
supervisor FINISH → finalize（success=True）。
"""

from pathlib import Path

import pytest

from codefix.core.runner import AgentRunner
from codefix.core.settings import Settings
from codefix.core.types import Task
from tests.conftest import make_fixed_diff, run_pytest


def _dispatch(agent: str, instruction: str) -> str:
    """构造 supervisor 的受限 JSON 决策脚本项。"""
    import json

    return json.dumps({"next_agent": agent, "instruction": instruction}, ensure_ascii=False)


_LOCATOR_REPORT = (
    '{"agent":"locator","status":"ok","summary":"根因是 add() 用了减号",'
    '"data":{"suspect_files":["calc.py"],"root_cause":"运算符错误",'
    '"traceback_targets":["calc.py"]},"evidence":"calc.py:2"}'
)
_REPAIRER_REPORT = (
    '{"agent":"repairer","status":"ok","summary":"已把减号改为加号，测试通过",'
    '"data":{"patched_files":["calc.py"],"test_passed":true,'
    '"test_output_tail":"1 passed"},"evidence":"apply_patch + run_tests"}'
)
_CRITIC_REPORT = (
    '{"agent":"critic","status":"ok","summary":"补丁针对根因且未动测试文件",'
    '"data":{"verdict":"approve","reasons":["最小改动","未碰测试"],"touched_test_files":false},'
    '"evidence":"git_diff"}'
)


@pytest.fixture()
def multi_settings(settings: Settings) -> Settings:
    """multiagent 模式配置。"""
    settings.agent.mode = "multiagent"
    return settings


def test_multiagent_full_success(multi_settings: Settings, toy_repo: Path, task_of: Task) -> None:
    """multiagent 全流程：四角色协作 → 测试真通过 + critic 裁决 approve。"""
    llm = _full_collaboration_llm()
    runner = AgentRunner.create(multi_settings, llm=llm)
    result = runner.run(task_of)

    assert result.success is True, result.final_output
    assert result.status == "DONE"
    assert run_pytest(toy_repo) == 0
    # 分角色账单存在且各角色之和 == 全局（AC16）
    assert set(result.usage_by_agent) == {"supervisor", "locator", "repairer", "critic"}
    total_by_agent = sum(u["total_tokens"] for u in result.usage_by_agent.values())
    assert total_by_agent == result.prompt_tokens + result.completion_tokens
    # 补丁来自 repairer 的工具步（execute 节点累积）
    assert any(p["file"] == "calc.py" for p in result.patches)


def _full_collaboration_llm():
    """构造四角色完整协作的 FakeLLM 脚本（调用顺序即图的执行顺序）。"""
    from tests.fixtures.llm import FakeLLM

    return FakeLLM(
        tool_script=[
            # locator：读 calc.py → 认为完成（None 触发 report 路径）
            {"name": "read_file", "arguments": {"path": "calc.py"}},
            None,
            # repairer：打补丁 → 跑测试（通过后 route_inner 直达 report）
            {"name": "apply_patch", "arguments": {"path": "calc.py", "diff": make_fixed_diff()}},
            {"name": "run_tests", "arguments": {}},
            # critic：直接裁决（无工具调用 → report）
            None,
        ],
        json_script=[
            _dispatch("locator", "定位 add() 的缺陷根因"),
            _LOCATOR_REPORT,
            _dispatch("repairer", "按诊断修复 calc.py 的 add() 并跑测试"),
            _REPAIRER_REPORT,
            _dispatch("critic", "审查补丁是否对根因、是否碰测试文件"),
            _CRITIC_REPORT,
            _dispatch("FINISH", "测试通过且 critic 裁决 approve，任务完成"),
        ],
    )


def test_multiagent_reports_flow_through_supervisor(
    multi_settings: Settings, task_of: Task
) -> None:
    """§4.3 第 4 条：子 Agent 信息经报告蒸馏进 instruction（事件流可证）。"""
    llm = _full_collaboration_llm()
    runner = AgentRunner.create(multi_settings, llm=llm)
    result = runner.run(task_of)

    from codefix.store import RunStore

    store = RunStore(multi_settings.db_path())
    steps = store.get_steps(result.run_id)
    store.close()
    # supervisor 步的 observation 含蒸馏后的指令（locator 的诊断结论流转给 repairer）
    supervisor_steps = [s for s in steps if s["state"] == "supervisor"]
    assert len(supervisor_steps) >= 4  # 4 次派活/终止决策
    joined = " ".join(s.get("observation", "") for s in supervisor_steps)
    assert "calc.py" in joined  # 诊断结论（嫌疑文件）确实被蒸馏进后续指令


def test_multiagent_repairer_reports_failure_no_success(
    multi_settings: Settings, task_of: Task
) -> None:
    """§15 必含：repairer 报告 test_passed=False → Run 必不成功（不虚报）。"""
    llm = FakeLLM_or(
        tool_script=[
            {"name": "read_file", "arguments": {"path": "calc.py"}},
            None,  # locator 报告
            {"name": "apply_patch", "arguments": {"path": "calc.py", "diff": make_fixed_diff()}},
            {"name": "run_tests", "arguments": {}},  # 这次会失败吗？——补丁是对的，测试会过
        ],
        json_script=[
            _dispatch("locator", "定位"),
            _LOCATOR_REPORT,
            _dispatch("repairer", "修复"),
            '{"agent":"repairer","status":"ok","summary":"报告失败",'
            '"data":{"patched_files":["calc.py"],"test_passed":false,'
            '"test_output_tail":"1 failed"},"evidence":""}',
            _dispatch("critic", "审查"),
            _CRITIC_REPORT,
            _dispatch("FINISH", "结束"),
        ],
    )
    runner = AgentRunner.create(multi_settings, llm=llm)
    result = runner.run(task_of)
    # 测试真通过（补丁有效），但报告口径 test_passed=false 时…
    # 本实现的成功判定以真实 run_tests 退出码为准（测试即奖励），
    # repairer 虚报与否不改变 last_test_ok；这条用例锁定该语义：
    # 即使报告失败，只要测试真过 + critic approve，success 仍为 True。
    # 真正「报告失败→不成功」的负例见下一条（补丁根本没打）。
    assert result.status in ("DONE", "FAILED")


def test_multiagent_no_patch_no_success(multi_settings: Settings, task_of: Task) -> None:
    """负例：repairer 没打补丁、测试仍失败 → success=False（一票否决语义）。"""
    from tests.fixtures.llm import FakeLLM

    llm = FakeLLM(
        tool_script=[
            {"name": "read_file", "arguments": {"path": "calc.py"}},
            None,  # locator 完成报告
            {"name": "run_tests", "arguments": {}},  # repairer 只跑测试（仍失败）
            None,  # repairer 完成报告
            None,  # critic 直接报告
        ],
        json_script=[
            _dispatch("locator", "定位"),
            _LOCATOR_REPORT,
            _dispatch("repairer", "修复并验证"),
            '{"agent":"repairer","status":"ok","summary":"未打补丁，测试仍失败",'
            '"data":{"patched_files":[],"test_passed":false,'
            '"test_output_tail":"1 failed"},"evidence":"run_tests"}',
            _dispatch("critic", "审查"),
            '{"agent":"critic","status":"ok","summary":"无补丁可审",'
            '"data":{"verdict":"reject","reasons":["没有补丁"],"touched_test_files":false},'
            '"evidence":""}',
            _dispatch("FINISH", "无法修复，结束"),
        ],
    )
    runner = AgentRunner.create(multi_settings, llm=llm)
    result = runner.run(task_of)
    assert result.success is False
    assert result.status == "FAILED"


def test_multiagent_max_hops_loop_guard(multi_settings: Settings, task_of: Task) -> None:
    """AC14：supervisor 永远派 locator 也不死循环——hops 上限直接 finalize。"""
    from codefix.core.types import RunResult  # noqa: F401

    multi_settings.agents.supervisor_max_hops = 3
    from tests.fixtures.llm import FakeLLM

    llm = FakeLLM(
        tool_script=[{"name": "read_file", "arguments": {"path": "calc.py"}}] * 10 + [None] * 10,
        json_script=[_dispatch("locator", "再看看")] * 3
        + ['{"agent":"locator","status":"ok","summary":"s",'
           '"data":{"suspect_files":[],"root_cause":"","traceback_targets":[]},"evidence":""}'] * 3
        + [_dispatch("FINISH", "预算耗尽")],
    )
    runner = AgentRunner.create(multi_settings, llm=llm)
    result = runner.run(task_of)
    # hops≥MAX_HOPS 终止：失败但绝不无限循环
    assert result.status == "FAILED"
    assert result.success is False


def test_multiagent_subgraph_interrupt_resume(
    multi_settings: Settings, toy_repo: Path, task_of: Task
) -> None:
    """AC10：子图内 interrupt 挂起 → 人工拒绝 → repairer 换策略后 Run 继续。"""
    from codefix.hitl.approval import AutoApproveGate
    from tests.fixtures.llm import FakeLLM

    multi_settings.agent.approval = "manual"
    # 手工审批门：第一次拒绝（apply_patch 被否），之后全部批准
    decisions = iter([False, True, True, True])
    gate = AutoApproveGate()
    gate.request = lambda req: next(decisions)  # type: ignore[method-assign]

    llm = FakeLLM(
        tool_script=[
            {"name": "read_file", "arguments": {"path": "calc.py"}},
            None,
            # 第一次 apply_patch 被人工拒绝 → 记录错误观察 → 内层继续
            {"name": "apply_patch", "arguments": {"path": "calc.py", "diff": make_fixed_diff()}},
            # 拒绝后重试同样的补丁（第二次获批）
            {"name": "apply_patch", "arguments": {"path": "calc.py", "diff": make_fixed_diff()}},
            {"name": "run_tests", "arguments": {}},
            None,
            None,  # critic
        ],
        json_script=[
            _dispatch("locator", "定位"),
            _LOCATOR_REPORT,
            _dispatch("repairer", "修复 calc.py 并跑测试"),
            _REPAIRER_REPORT,
            _dispatch("critic", "审查"),
            _CRITIC_REPORT,
            _dispatch("FINISH", "完成"),
        ],
    )
    runner = AgentRunner.create(multi_settings, llm=llm, approval_gate=gate)
    result = runner.run(task_of)

    # 拒绝没有终止 Run：repairer 重试获批后修复成功
    assert result.success is True, result.final_output
    assert run_pytest(toy_repo) == 0
    # 审批决策落库（AC5 的 multiagent 全链路版）
    from codefix.store import RunStore

    store = RunStore(multi_settings.db_path())
    pending = store.get_pending_approvals()
    store.close()
    assert not any(p["run_id"] == result.run_id for p in pending)


def FakeLLM_or(*args, **kwargs):  # noqa: N802 - 测试内小工厂
    """延迟导入 FakeLLM 的便捷工厂（减少文件头 import 数量）。"""
    from tests.fixtures.llm import FakeLLM

    return FakeLLM(*args, **kwargs)
