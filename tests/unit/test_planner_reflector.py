"""Unit：Planner / Reflector 的 JSON 解析与规则回退（规格 §8.7/§10.6/§15）。"""


from codefix.core.planner import Planner
from codefix.core.reflector import Reflector
from codefix.core.settings import Settings
from codefix.core.types import ContextBundle, Step, Task
from tests.fixtures.llm import FakeLLM


def _task() -> Task:
    """最小任务。"""
    return Task(repo_path="/r", test_command="pytest")


def test_planner_valid_json(conf: Settings) -> None:
    """合法 JSON：steps/rationale 正确落进 Plan。"""
    llm = FakeLLM(json_script=['{"steps": ["跑测试", "改 calc.py"], "rationale": "r"}'])
    plan = Planner(llm, conf).plan(_task(), ContextBundle())
    assert plan.steps == ["跑测试", "改 calc.py"]
    assert plan.rationale == "r"


def test_planner_garbage_falls_back(conf: Settings) -> None:
    """两轮都解析失败 → §10.6 单步回退计划（不抛错）。"""
    llm = FakeLLM(json_script=["垃圾输出", "还是垃圾"])
    plan = Planner(llm, conf).plan(_task(), ContextBundle())
    assert len(plan.steps) == 1
    assert "回退" in plan.rationale or "traceback" in plan.steps[0]


def test_planner_empty_steps_falls_back(conf: Settings) -> None:
    """steps 为空数组同样视为无效输出 → 回退。"""
    llm = FakeLLM(json_script=['{"steps": [], "rationale": "x}', '{"steps": [], "rationale": "y"}'])
    plan = Planner(llm, conf).plan(_task(), ContextBundle())
    assert plan.steps  # 回退计划非空


def test_planner_prompt_contains_task_and_context(conf: Settings) -> None:
    """提示词占位符 {task} {context} 已替换（不残留花括号占位符）。"""
    captured: dict[str, str] = {}

    class _CaptureLLM(FakeLLM):
        """截获实际发出的 prompt。"""

        def chat(self, messages, tools=None, **kwargs):  # noqa: ANN001, ANN202
            captured["prompt"] = messages[0].content
            return super().chat(messages, tools=tools, **kwargs)

    llm = _CaptureLLM(json_script=['{"steps": ["a"], "rationale": "r"}'])
    llm.chat  # 惰性标记
    Planner(llm, conf).plan(
        Task(repo_path="/my/repo", test_command="pytest -x"), ContextBundle(files={"a.py": "src"})
    )
    # 任务信息以「工作目录」表述进入提示词，不泄漏绝对路径（防参数拼前缀）
    assert "pytest -x" in captured["prompt"]
    assert "src" in captured["prompt"]
    assert "/my/repo" not in captured["prompt"]
    assert "{task}" not in captured["prompt"] and "{context}" not in captured["prompt"]


def test_reflector_valid_json(conf: Settings) -> None:
    """合法 JSON：三字段正确落进 Reflection。"""
    llm = FakeLLM(
        json_script=['{"analysis": "测试失败", "next_action": "改 calc.py",'
                     ' "should_replan": false}']
    )
    result = Reflector(llm, conf).reflect(_task(), [], "obs")
    assert result.analysis == "测试失败"
    assert result.should_replan is False


def test_reflector_replan_flag(conf: Settings) -> None:
    """should_replan=true 触发重规划路由判据。"""
    llm = FakeLLM(
        json_script=['{"analysis": "方向错了", "next_action": "重规划", "should_replan": true}']
    )
    result = Reflector(llm, conf).reflect(_task(), [], "obs")
    assert result.should_replan is True


def test_reflector_garbage_falls_back(conf: Settings) -> None:
    """解析失败 → §10.6 规则回退（继续验证、不 replan）。"""
    llm = FakeLLM(json_script=["垃圾", "垃圾2"])
    result = Reflector(llm, conf).reflect(_task(), [Step(idx=0, state="record")], "obs")
    assert "回退" in result.analysis
    assert "run_tests" in result.next_action
    assert result.should_replan is False


def test_reflector_string_bool_coercion(conf: Settings) -> None:
    """should_replan 为字符串 "false" → 收敛为布尔 False（防路由踩坑）。"""
    llm = FakeLLM(
        json_script=['{"analysis": "a", "next_action": "n", "should_replan": "false"}']
    )
    result = Reflector(llm, conf).reflect(_task(), [], "obs")
    assert result.should_replan is False
