"""E2E：玩具仓库完整 Run + 防死循环注入 + 异步运行（规格 §15 E2E 节）。

与 integration 的分工：这里覆盖「把系统改坏之后仍不出事故」的负路径与
arun 异步入口。
"""

from pathlib import Path

import pytest

from codefix.core.runner import AgentRunner
from codefix.core.settings import Settings
from codefix.core.types import Task
from tests.conftest import make_fixed_diff, run_pytest
from tests.fixtures.llm import FakeLLM


def _dispatch_json(agent: str, instruction: str) -> str:
    """supervisor 决策脚本项工厂。"""
    import json

    return json.dumps({"next_agent": agent, "instruction": instruction}, ensure_ascii=False)


@pytest.mark.asyncio
async def test_arun_react_success(settings: Settings, toy_repo: Path, task_of: Task) -> None:
    """arun 异步入口与 run 同语义（§8.6 签名）。"""
    import asyncio

    settings.agent.mode = "react"
    llm = FakeLLM(
        tool_script=[
            {"name": "apply_patch", "arguments": {"path": "calc.py", "diff": make_fixed_diff()}},
            {"name": "run_tests", "arguments": {}},
        ],
        json_script=['{"analysis": "ok", "next_action": "继续", "should_replan": false}'],
    )
    runner = AgentRunner.create(settings, llm=llm)
    result = await runner.arun(task_of)
    assert result.success is True
    assert await asyncio.to_thread(run_pytest, toy_repo) == 0


def test_e2e_broken_supervisor_prompt_still_terminates(
    settings: Settings, task_of: Task
) -> None:
    """AC14：supervisor 提示词改坏（Mock 全吐垃圾）→ FINISH 回退且不无限循环。"""
    settings.agent.mode = "multiagent"
    # 垃圾脚本：supervisor 的每次决策输出都是不可解析文本
    llm = FakeLLM(
        tool_script=[],
        json_script=[" supervisorsays 垃圾垃圾"] * 10,
    )
    runner = AgentRunner.create(settings, llm=llm)
    result = runner.run(task_of)
    # 解析失败 → 规则回退 FINISH → 立即 finalize，绝不无限派活
    assert result.status == "FAILED"
    assert result.success is False
    # FINISH 回退的终态文本必含三者之一（回退说明/目标名/结束措辞）
    output = result.final_output
    assert "回退" in output or "FINISH" in output or "结束" in output


def test_e2e_run_level_exception_captured(settings: Settings, toy_repo: Path) -> None:
    """§14：Run 级异常收敛为 FAILED 结果（final_output 带前缀），轨迹保留。"""
    settings.agent.mode = "react"
    llm = FakeLLM(tool_script=[], json_script=[])  # 空脚本：首个 decide 即抛
    runner = AgentRunner.create(settings, llm=llm)
    task = Task(repo_path=str(toy_repo), test_command="python -m pytest -q .")
    result = runner.run(task)
    assert result.status == "FAILED"
    assert result.final_output.startswith("[运行异常]")
