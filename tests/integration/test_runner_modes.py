"""Integration：AgentRunner 全流程（FakeLLM 驱动，规格 §15 三种模式各一条）。

react 脚本：read_file → apply_patch → run_tests（通过）→ finalize。
"""

from pathlib import Path

from codefix.core.runner import AgentRunner
from codefix.core.settings import Settings
from codefix.core.types import Task
from tests.conftest import make_fixed_diff, run_pytest
from tests.fixtures.llm import FakeLLM


def test_runner_react_full_success(settings: Settings, toy_repo: Path, task_of: Task) -> None:
    """react 模式全流程：FakeLLM 三步修复 → 测试真通过（AC1 等价链路）。"""
    settings.agent.mode = "react"
    llm = FakeLLM(
        tool_script=[
            {"name": "read_file", "arguments": {"path": "calc.py"}},
            {"name": "apply_patch", "arguments": {"path": "calc.py", "diff": make_fixed_diff()}},
            {"name": "run_tests", "arguments": {}},
        ],
        # 反思节奏：record → reflect → decide；测试通过那轮 record 直达 finalize
        json_script=['{"analysis": "ok", "next_action": "继续", "should_replan": false}'] * 2,
    )
    runner = AgentRunner.create(settings, llm=llm)
    result = runner.run(task_of)

    # 结算断言：测试即奖励——仓库里的 pytest 真的通过了
    assert result.success is True, result.final_output
    assert result.status == "DONE"
    assert run_pytest(toy_repo) == 0
    # 轨迹与补丁落库
    assert result.steps == 3
    assert any(p["file"] == "calc.py" for p in result.patches)
    # 用量记账：3 次 decide + 2 次 reflect，每次 (100 prompt + 50 completion)
    assert result.prompt_tokens == 500
    assert result.completion_tokens == 250


def test_runner_react_budget_exceeded(settings: Settings, toy_repo: Path, task_of: Task) -> None:
    """AC7：max_steps 耗尽 → BUDGET_EXCEEDED（不无限循环）。"""
    settings.agent.mode = "react"
    settings.agent.max_steps = 2
    # 脚本永不 finish：读文件循环到预算耗尽（FakeLLM 队列循环供给）
    llm = FakeLLM(
        tool_script=[{"name": "read_file", "arguments": {"path": "calc.py"}}] * 50,
        json_script=['{"analysis": "a", "next_action": "n", "should_replan": false}'] * 50,
    )
    runner = AgentRunner.create(settings, llm=llm)
    result = runner.run(task_of)
    assert result.status == "BUDGET_EXCEEDED"
    assert result.success is False


def test_runner_react_deny_loop_recovers(settings: Settings, task_of: Task) -> None:
    """Guard DENY 写错误观察 → reflect → decide 换策略（不中断 Run）。"""
    settings.agent.mode = "react"
    llm = FakeLLM(
        tool_script=[
            # 第一步：试图写测试文件（auto 模式被 Guard DENY，AC15 全链路）
            {"name": "apply_patch", "arguments": {"path": "test_calc.py", "diff": "x"}},
            # 反思后改走合法路径
            {"name": "read_file", "arguments": {"path": "calc.py"}},
            # 主动收尾（done=True → finalize）
            {"name": "finish", "arguments": {"summary": "无法继续修复"}},
        ],
        json_script=[
            '{"analysis": "改测试被拒，改看实现", '
            '"next_action": "read_file", "should_replan": false}',
        ] * 2,
    )
    runner = AgentRunner.create(settings, llm=llm)
    result = runner.run(task_of)
    # DENY 后 Run 未崩溃且继续（budget 允许内自然收尾或测试未过 FAILED）
    assert result.status in ("FAILED", "BUDGET_EXCEEDED")
    from codefix.store import RunStore

    store = RunStore(settings.db_path())
    steps = store.get_steps(result.run_id)
    store.close()
    denied = [s for s in steps if "Guard 拒绝" in (s.get("observation") or "")]
    assert denied, "DENY 观察应落库可见"
    assert any(s.get("tool") == "read_file" for s in steps)


def test_reflection_guidance_reaches_decide_prompt(settings: Settings, task_of: Task) -> None:
    """reflect → decide 信息通道：反思结论回流进下一轮 decide 的提示词。

    实测教训（run-142fc667457b）：反思只存状态不进观察时，decide 的
    {observation} 只有工具输出，模型收不到「该打补丁」引导而死循环。
    """
    from codefix.core.types import ChatResponse, ToolCall
    from tests.fixtures.llm import FakeLLM

    settings.agent.mode = "react"

    class _CaptureLLM(FakeLLM):
        """截获每轮 decide 提示词的 FakeLLM。"""

        def __init__(self) -> None:
            super().__init__(tool_script=[], json_script=[])
            self.decide_prompts: list[str] = []

        def chat(self, messages, tools=None, **kwargs):  # noqa: ANN001, ANN202
            if tools is not None:
                self.decide_prompts.append(messages[-1].content)
                # 第一轮读文件；后续轮若有反思引导则 finish（测试终点）
                if len(self.decide_prompts) == 1:
                    return ChatResponse(
                        content="读", tool_calls=[
                            ToolCall(id="c1", name="read_file", arguments={"path": "calc.py"})
                        ], model="cap", usage={},
                    )
                return ChatResponse(
                    content="收尾", tool_calls=[
                        ToolCall(id="c2", name="finish", arguments={"summary": "通道验证"})
                    ], model="cap", usage={},
                )
            return ChatResponse(
                content='{"analysis": "已确认根因：add() 用了减号", '
                        '"next_action": "立即用 apply_patch 修改 calc.py", '
                        '"should_replan": false}',
                model="cap", usage={},
            )

    llm = _CaptureLLM()
    runner = AgentRunner.create(settings, llm=llm)
    result = runner.run(task_of)

    assert "通道验证" in result.final_output
    # 第二轮 decide 的提示词必须含反思引导（通道打通的硬断言）
    assert len(llm.decide_prompts) >= 2
    assert "[反思]" in llm.decide_prompts[1]
    assert "已确认根因" in llm.decide_prompts[1]
    assert "[下一步意图]" in llm.decide_prompts[1]


def test_guard_repeat_deadlock_denied(settings: Settings, task_of: Task) -> None:
    """重复锁死硬闸：同一调用连续第 4 次被 DENY 并给破锁指令。

    实测教训（t007 multiagent）：temperature=0 的模型会连读同一文件
    十几遍烧光预算——五级校验对此无感，硬闸在观察里注入破锁指令。
    """
    from codefix.core.types import ChatResponse, ToolCall
    from tests.fixtures.llm import FakeLLM

    settings.agent.mode = "react"

    class _SpinLLM(FakeLLM):
        """恒定发同一调用的死循环模型。"""

        def chat(self, messages, tools=None, **kwargs):  # noqa: ANN001, ANN202
            if tools is not None:
                call = ToolCall(id="c", name="read_file", arguments={"path": "calc.py"})
                return ChatResponse(
                    content="再读一遍", tool_calls=[call], model="spin",
                    usage={"prompt_tokens": 10, "completion_tokens": 5},
                )
            return ChatResponse(
                content='{"analysis": "a", "next_action": "n", "should_replan": false}',
                model="spin", usage={"prompt_tokens": 10, "completion_tokens": 5},
            )

    llm = _SpinLLM()
    runner = AgentRunner.create(settings, llm=llm)
    result = runner.run(task_of)

    from codefix.store import RunStore

    store = RunStore(settings.db_path())
    rows = store.get_steps(result.run_id)
    store.close()
    read_calls = [r for r in rows if r["tool"] == "read_file"]
    denied = [r for r in read_calls if "重复锁死" in (r.get("observation") or "")]
    # 前 3 次放行、第 4 次起全部拦截，且观察里带破锁指令
    assert len(read_calls) >= 4
    assert denied, "第 4 次起的重复调用应被硬闸 DENY"
    assert len(denied) == len(read_calls) - _ALLOWED_REPEATS
    # DENY 的观察必须含改变策略的明确指令（破锁关键，单选不给退路）
    assert "改变策略" in denied[0]["observation"]
    assert "apply_patch" in denied[0]["observation"]
    # repairer 的 decide 提示词应含持久职责提醒（内层无 reflect 的补偿）
    if hasattr(llm, "decide_prompts"):
        assert any("职责提醒" in p for p in llm.decide_prompts)


_ALLOWED_REPEATS = 3  # 硬闸放行的重复次数上限（与 nodes._REPEAT_DENY_THRESHOLD 对齐）


def test_runner_multi_tool_calls_queued(settings: Settings, task_of: Task) -> None:
    """多工具调用入队排空：一次 LLM 决策发出的成组调用全部执行（不丢弃）。

    实测教训：真实 DeepSeek 常一次发 2 个工具调用，旧实现静默丢弃第二个，
    模型以为已执行而死循环烧光 20 步预算（run-df24312c9f54 的病灶）。
    """
    from codefix.core.types import ChatResponse, ToolCall
    from tests.fixtures.llm import FakeLLM

    settings.agent.mode = "react"

    class _MultiCallLLM(FakeLLM):
        """首轮返回两个调用的 LLM（read_file + finish 成组意图）。"""

        def __init__(self) -> None:
            super().__init__(tool_script=[], json_script=[])
            self.llm_decide_calls = 0

        def chat(self, messages, tools=None, **kwargs):  # noqa: ANN001, ANN202
            if tools is not None:
                self.llm_decide_calls += 1
                # 模型一次表达两个意图：先读、再收尾
                return ChatResponse(
                    content="先读后收尾",
                    tool_calls=[
                        ToolCall(id="c1", name="read_file", arguments={"path": "calc.py"}),
                        ToolCall(id="c2", name="finish", arguments={"summary": "队列完成"}),
                    ],
                    model="multi",
                    usage={"prompt_tokens": 100, "completion_tokens": 50},
                )
            return ChatResponse(
                content='{"analysis": "a", "next_action": "n", "should_replan": false}',
                model="multi",
                usage={"prompt_tokens": 100, "completion_tokens": 50},
            )

    llm = _MultiCallLLM()
    runner = AgentRunner.create(settings, llm=llm)
    result = runner.run(task_of)

    # 两个调用都执行了：read_file 步 + finish 步，且只花了一次 LLM 决策
    from codefix.store import RunStore

    store = RunStore(settings.db_path())
    rows = store.get_steps(result.run_id)
    store.close()
    executed = [r["tool"] for r in rows if r["tool"]]
    assert "read_file" in executed and "finish" in executed
    assert llm.llm_decide_calls == 1  # 第二个调用走队列、零额外 LLM 调用
    assert result.status == "FAILED"  # finish 收尾但测试未通过
    assert "队列完成" in result.final_output


def test_runner_recursion_exhaustion_graceful(settings: Settings, task_of: Task) -> None:
    """递归上限耗尽：优雅结算 FAILED（不留 RUNNING 孤儿、不外抛异常）。

    场景：decide 永不产出工具调用 + reflect 永远 replan——一个不消耗
    record 步数的纯空转循环，只能靠 recursion_limit 截停（真实教训：
    真实 LLM 曾在 8 轮后撞此墙炸成 [运行异常]）。
    """
    from codefix.core.types import ChatResponse
    from tests.fixtures.llm import FakeLLM

    settings.agent.mode = "react"

    class _SpinLLM(FakeLLM):
        """永动 FakeLLM：decide 无调用、reflect 永远 replan。"""

        def chat(self, messages, tools=None, **kwargs):  # noqa: ANN001, ANN202
            if tools is not None:
                return ChatResponse(
                    content="我想想……", tool_calls=[],
                    model="spin", usage={"prompt_tokens": 10, "completion_tokens": 5},
                )
            return ChatResponse(
                content='{"analysis": "继续", "next_action": "继续", "should_replan": true}',
                tool_calls=[], model="spin",
                usage={"prompt_tokens": 10, "completion_tokens": 5},
            )

    runner = AgentRunner.create(settings, llm=_SpinLLM())
    result = runner.run(task_of)

    # 优雅收尾的三断言：不抛异常、终态清晰、runs 表无孤儿 RUNNING 行
    assert result.status == "FAILED"
    assert "递归上限耗尽" in result.final_output
    from codefix.store import RunStore

    store = RunStore(settings.db_path())
    info = store.get_run(result.run_id)
    store.close()
    assert info["status"] == "FAILED"
    # 不留孤儿：本次 Run 只有一行，且已终结
    assert info["run_id"] == result.run_id


def test_runner_plan_execute_full_success(
    settings: Settings, toy_repo: Path, task_of: Task
) -> None:
    """plan_execute 模式全流程：plan 节点在前，其余与 react 同构。"""
    settings.agent.mode = "plan_execute"
    llm = FakeLLM(
        tool_script=[
            {"name": "read_file", "arguments": {"path": "calc.py"}},
            {"name": "apply_patch", "arguments": {"path": "calc.py", "diff": make_fixed_diff()}},
            {"name": "run_tests", "arguments": {}},
        ],
        json_script=[
            '{"steps": ["读 calc.py", "打补丁改运算符", "跑测试"], '
            '"rationale": "traceback 指向 add()"}',
            '{"analysis": "继续", "next_action": "打补丁", "should_replan": false}',
            '{"analysis": "继续", "next_action": "跑测试", "should_replan": false}',
        ],
    )
    runner = AgentRunner.create(settings, llm=llm)
    result = runner.run(task_of)
    assert result.success is True, result.final_output
    assert run_pytest(toy_repo) == 0

    # 步骤类型齐全：plan 步在工具步之前（steps 表顺序验证）
    from codefix.store import RunStore

    store = RunStore(settings.db_path())
    rows = store.get_steps(result.run_id)
    store.close()
    states = [r["state"] for r in rows]
    assert "plan" in states
    assert states.index("plan") < next(i for i, s in enumerate(states) if s == "record")
    assert "diagnose" in states


def test_runner_trace_events_complete(settings: Settings, toy_repo: Path, task_of: Task) -> None:
    """AC17：一次 Run 产出 run_start→…→run_end 完整事件流。"""
    settings.agent.mode = "react"
    llm = FakeLLM(
        tool_script=[
            {"name": "read_file", "arguments": {"path": "calc.py"}},
            {"name": "apply_patch", "arguments": {"path": "calc.py", "diff": make_fixed_diff()}},
            {"name": "run_tests", "arguments": {}},
        ],
        json_script=['{"analysis": "ok", "next_action": "继续", "should_replan": false}'] * 2,
    )
    runner = AgentRunner.create(settings, llm=llm)
    result = runner.run(task_of)
    assert result.success is True  # 前置：流完整的前提是 Run 正常走完

    from codefix.store import TraceStore

    trace = TraceStore(settings.traces_dir())
    # 事件流回放与 steps 表内容一致（AC17 的 replay 一致性）
    replayed = trace.replay(result.run_id)
    assert replayed, "事件流应含 tool_result 事件"
    # run_start / run_end 事件在文件里
    import json as _json

    lines = (Path(settings.store.traces_dir) / f"{result.run_id}.events.jsonl").read_text(
        encoding="utf-8"
    ).strip().splitlines()
    events = [_json.loads(line) for line in lines]
    names = [e["event"] for e in events]
    assert names[0] == "run_start"
    # run_end 由 finalize 发出（其后仅剩 finalize 的 node_exit 观测事件）
    assert "run_end" in names and names.index("run_end") > names.index("run_start")
    # llm_call 事件齐全（每次 LLM 调用返回都记录）
    assert names.count("llm_call") >= 1
