"""Unit：supervisor 受限 JSON 解析 / FINISH 回退 / AgentReport 校验蒸馏（§15）。"""


from codefix.core.agents.reports import (
    distill_from_reports,
    fallback_report,
    render_reports,
    validate_report,
)
from codefix.core.agents.roles import ROLE_TOOLS, build_role_registry
from codefix.core.agents.supervisor import make_supervisor_node, route_after_supervisor
from codefix.core.nodes import NODE_FINALIZE, GraphDeps
from codefix.core.types import AgentReport, Usage
from tests.fixtures.llm import FakeLLM

# ── reports.py ─────────────────────────────────────────────────────────────────


def test_validate_report_locator_lists() -> None:
    """locator data：三键补全 + 列表收敛。"""
    data = validate_report("locator", {"suspect_files": "calc.py"})
    assert data["suspect_files"] == ["calc.py"]
    assert data["root_cause"] == ""
    assert data["traceback_targets"] == []


def test_validate_report_repairer_test_passed_strict() -> None:
    """repairer data：test_passed 只认真布尔/可信字符串，其余 False。"""
    strict = validate_report("repairer", {"test_passed": True})
    assert strict["test_passed"] is True
    loose = validate_report("repairer", {"test_passed": "true"})
    assert loose["test_passed"] is True
    fake = validate_report("repairer", {"test_passed": "definitely"})
    assert fake["test_passed"] is False  # 宁可失败不虚报


def test_validate_report_critic_verdict_coercion() -> None:
    """critic data：非法 verdict 保守回退 reject。"""
    data = validate_report("critic", {"verdict": "无所谓"})
    assert data["verdict"] == "reject"
    data_ok = validate_report("critic", {"verdict": "approve"})
    assert data_ok["verdict"] == "approve"


def test_fallback_report_repairer_test_passed_false() -> None:
    """§10.6：repairer 回退报告 test_passed=False（必含用例）。"""
    report = fallback_report("repairer")
    assert report.status == "failed"
    assert report.data["test_passed"] is False


def test_render_and_distill_reports() -> None:
    """渲染五段文本块 + 蒸馏摘要含 test_passed/verdict 关键信息。"""
    reports = [
        AgentReport(agent="locator", status="ok", summary="定位到 add()",
                    data={"suspect_files": ["calc.py"], "root_cause": "运算符错",
                          "traceback_targets": []}, evidence="calc.py:2"),
        AgentReport(agent="repairer", status="ok", summary="已修补",
                    data={"patched_files": ["calc.py"], "test_passed": True,
                          "test_output_tail": "1 passed"}),
    ]
    rendered = render_reports(reports)
    assert "角色: locator" in rendered and "运算符错" in rendered
    distilled = distill_from_reports(reports)
    assert "test_passed=True" in distilled and "calc.py" in distilled


# ── roles.py：权限隔离（AC13） ────────────────────────────────────────────────


def test_role_tools_matrix() -> None:
    """角色矩阵（§8.2 原文）：supervisor 空；critic 无任何写工具。"""
    assert ROLE_TOOLS["supervisor"] == []
    assert not set(ROLE_TOOLS["critic"]) & {"write_file", "apply_patch", "git_restore"}
    assert "write_file" in ROLE_TOOLS["repairer"]


def test_build_role_registry_locator_no_write(tmp_path) -> None:  # noqa: ANN001
    """AC13：locator 注册表视图不含 write_file/apply_patch（schemas 层面）。"""
    from codefix.core.settings import Settings
    from codefix.sandbox import create_sandbox
    from codefix.tools import build_registry

    conf = Settings()
    sandbox = create_sandbox(conf.sandbox, str(tmp_path))
    base = build_registry(repo_root=str(tmp_path), sandbox=sandbox, settings=conf,
                          test_command="pytest")
    view = build_role_registry(base=base, role="locator")
    names = view.list_names()
    assert "write_file" not in names and "apply_patch" not in names
    assert "read_file" in names and "run_tests" in names
    # schemas_for 同样不含（LLM 看不到的才是真隔离）
    schema_names = [s["function"]["name"] for s in view.schemas()]
    assert "write_file" not in schema_names


# ── supervisor 节点：受限 JSON 与 FINISH 回退（AC12/AC14） ───────────────────


def _deps(conf, llm, tmp_path):  # noqa: ANN001, ANN202
    """构造带 Guard 与假 store/trace 的最小 GraphDeps（绕开全量装配）。"""
    from codefix.core.guard import Guard

    class _NullStore:
        """不落库的桩 store（supervisor 节点的持久化在集成测试覆盖）。"""

        def append_step(self, *args, **kwargs):  # noqa: ANN002, ANN003
            return None

    class _NullTrace:
        """不落盘的桩 trace。"""

        def emit(self, *args, **kwargs):  # noqa: ANN002, ANN003
            return None

    deps = object.__new__(GraphDeps)
    deps.settings = conf
    deps.llm = llm
    deps.guard = Guard(conf, tmp_path)
    deps.store = _NullStore()
    deps.trace = _NullTrace()
    deps.mode = "multiagent"
    return deps


def _state(tmp_path):  # noqa: ANN001, ANN202
    """supervisor 输入状态：任务 + 空报告 + 新账本。"""
    from codefix.core.types import Task

    return {
        "task": Task(repo_path=str(tmp_path), test_command="pytest"),
        "run_id": "run-test",
        "usage": Usage(),
        "hops": 0,
        "reports": [],
        "usage_by_agent": {},
        "step_idx": -1,
    }


def test_supervisor_dispatch_valid_json(conf, tmp_path) -> None:  # noqa: ANN001
    """合法决策：next_agent/instruction/hops+1/distilled 进增量。"""
    llm = FakeLLM(json_script=['{"next_agent": "locator", "instruction": "定位 add() 的 bug"}'])
    node = make_supervisor_node(_deps(conf, llm, tmp_path))
    update = node(_state(tmp_path))
    assert update["next_agent"] == "locator"
    assert update["hops"] == 1
    assert "定位" in update["instruction"]


def test_supervisor_garbage_falls_back_to_finish(conf, tmp_path) -> None:  # noqa: ANN001
    """AC12：解析失败两轮 → 回退 FINISH（不猜、不重试到死）。"""
    llm = FakeLLM(json_script=["完全不是 JSON", "依然不是"])
    node = make_supervisor_node(_deps(conf, llm, tmp_path))
    update = node(_state(tmp_path))
    assert update["next_agent"] == "FINISH"
    assert "回退" in update["final_output"]


def test_supervisor_illegal_agent_value_falls_back(conf, tmp_path) -> None:  # noqa: ANN001
    """非法 next_agent（不在四值内）→ FINISH。"""
    llm = FakeLLM(json_script=['{"next_agent": "intern", "instruction": "x"}'])
    node = make_supervisor_node(_deps(conf, llm, tmp_path))
    update = node(_state(tmp_path))
    assert update["next_agent"] == "FINISH"


def test_supervisor_budget_exhausted_skips_llm(conf, tmp_path) -> None:  # noqa: ANN001
    """预算优先：耗尽时不问 LLM 直接 FINISH（脚本队列为空即证明没调用）。"""
    llm = FakeLLM(json_script=[])  # 空：任何 LLM 调用都会炸——预期零调用
    deps = _deps(conf, llm, tmp_path)
    state = _state(tmp_path)
    state["usage"].steps = conf.agent.max_steps  # 步数打满
    node = make_supervisor_node(deps)
    update = node(state)
    assert update["next_agent"] == "FINISH"
    assert "预算耗尽" in update["final_output"]
    assert llm.json_script == []  # 确实没有消耗任何 LLM 调用


def test_route_after_supervisor_hops_limit(conf, tmp_path) -> None:  # noqa: ANN001
    """AC14 路由闸：hops ≥ MAX_HOPS → finalize（无视 next_agent）。"""
    llm = FakeLLM(json_script=[])
    deps = _deps(conf, llm, tmp_path)
    route = route_after_supervisor(deps)
    state = _state(tmp_path)
    state["hops"] = conf.agents.supervisor_max_hops
    state["next_agent"] = "locator"  # 即使 LLM 想继续派活
    assert route(state) == NODE_FINALIZE


def test_route_after_supervisor_normal_dispatch(conf, tmp_path) -> None:  # noqa: ANN001
    """正常路径：next_agent=repairer 且预算充足 → 进 repairer 子图节点。"""
    llm = FakeLLM(json_script=[])
    deps = _deps(conf, llm, tmp_path)
    route = route_after_supervisor(deps)
    state = _state(tmp_path)
    state["next_agent"] = "repairer"
    assert route(state) == "repairer"
