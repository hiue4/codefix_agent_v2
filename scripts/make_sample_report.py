"""生成评估报告样例（交付物 §19.6）——OracleLLM 驱动的管道演示。

架构位置：本脚本位于 scripts/，上游是维护者手动运行（或 CI 样例生成步骤）；
下游调用 eval 包的 EvalHarness 与 benchmarks 仓库。

依赖边界：允许依赖 codefix 包、eval 包与标准库；不修改任何业务模块。

关键概念：
    - 「OracleLLM」：无状态伪 LLM——按提示词内容推断该回什么（规划/反思/
      派活/报告/工具调用），对 t001 任务永远输出正确修复。它验证的是评估
      管道端到端连通性（真实跑 pytest、真实落库、真实四模式对比表），
      **不构成真实 pass@1 结论**——真实评估需配置 DEEPSEEK_API_KEY 后运行
      `codefix eval --bench eval/benchmarks/tasks.jsonl`。
    - 「子集诚实性」：样例只跑 t001 一个任务；报告顶部有显式声明，禁止
      把样例数字当作全量结论引用（规格 §19.6 的红线）。

用法：
    .venv\\Scripts\\python.exe scripts\\make_sample_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from codefix.core.settings import load_settings  # noqa: E402
from codefix.core.types import ChatResponse, Message, ToolCall  # noqa: E402
from eval.harness import EvalHarness  # noqa: E402

# t001 的正确版本（内嵌自 benchmarks/generate.py 的 TASKS 数据）
_CORRECT_CALC = "def add(a, b):\n    return a + b\n"
_BUGGY_CALC = "def add(a, b):\n    return a - b\n"
_T001_REPO = PROJECT_ROOT / "eval" / "benchmarks" / "repos" / "repo_001_add_off_by_one"

_BANNER = (
    "> ⚠️ **样例声明**：本报告由 scripts/make_sample_report.py 的 OracleLLM（伪 LLM，"
    "对任务内嵌正确修复）驱动生成，任务子集 = {t001}，仅用于演示报告格式与评估管道连通性。"
    "**pass@1 数字不构成真实评估结论**；真实评估请在配置 DEEPSEEK_API_KEY 后运行：\n"
    "> `codefix eval --bench eval/benchmarks/tasks.jsonl --baseline single_shot`"
)


def _dispatch_json(agent: str, instruction: str) -> str:
    """supervisor 决策 JSON。

    Args:
        agent: 派活目标（locator|repairer|critic|FINISH）。
        instruction: 自包含指令文本。

    Returns:
        {"next_agent","instruction"} 两键 JSON 字符串。
    """
    return json.dumps({"next_agent": agent, "instruction": instruction}, ensure_ascii=False)


def _report_json(agent: str) -> str:
    """各角色报告 JSON（对 t001 恒真的结论）。

    Args:
        agent: 角色名（locator|repairer|critic）。

    Returns:
        对应角色的 §10.5 报告契约 JSON 字符串。
    """
    if agent == "locator":
        return json.dumps(
            {"agent": "locator", "status": "ok", "summary": "根因：add() 用减号",
             "data": {"suspect_files": ["calc.py"], "root_cause": "运算符错误",
                      "traceback_targets": ["calc.py"]},
             "evidence": "calc.py:2"}, ensure_ascii=False)
    if agent == "repairer":
        return json.dumps(
            {"agent": "repairer", "status": "ok", "summary": "已改运算符，测试通过",
             "data": {"patched_files": ["calc.py"], "test_passed": True,
                      "test_output_tail": "1 passed"},
             "evidence": "write_file + run_tests"}, ensure_ascii=False)
    return json.dumps(
        {"agent": "critic", "status": "ok", "summary": "补丁对根因且未碰测试文件",
         "data": {"verdict": "approve", "reasons": ["最小改动"], "touched_test_files": False},
         "evidence": "git_diff"}, ensure_ascii=False)


class OracleLLM:
    """按提示词内容推断响应的无状态伪 LLM（见模块 docstring）。"""

    def chat(self, messages: list[Message], tools: list[dict] | None = None,
             **kwargs: Any) -> ChatResponse:
        """推断当前该回什么（decide 工具调用 / 结构化 JSON 二分）。

        Args:
            messages: 对话消息（取最后一条的 content 做身份路由）。
            tools: 工具 schema（非 None = decide 阶段）。
            **kwargs: 兼容 BaseLLM 协议的透传参数。

        Returns:
            ChatResponse；decide 阶段带工具调用，结构化阶段带 JSON 文本。
        """
        prompt = messages[-1].content if messages else ""
        if tools is not None:
            return self._decide(prompt, tools)
        return self._structured(prompt)

    def as_langchain_model(self) -> OracleLLM:
        """协议满足即可。

        Args:
            无（协议方法）。

        Returns:
            self；演示脚本不使用 LangChain 生态。
        """
        return self

    def _decide(self, prompt: str, tools: list[dict]) -> ChatResponse:
        """decide 分支：读文件 → 写正确版 → 跑测试 的三段推进。

        Args:
            prompt: executor 提示词（含最近观察）。
            tools: 该轮可用工具 schema（判断角色权限用）。

        Returns:
            工具调用响应（locator 无写工具时返回无调用的文本响应）。
        """
        names = {t["function"]["name"] for t in tools}
        has_write = "write_file" in names
        # 写入后（观察为「已写入…」）→ 立即跑测试验证
        if "已写入" in prompt and "run_tests" in names:
            call = ToolCall(id="c3", name="run_tests", arguments={})
            return self._resp("跑测试验证", [call])
        # 观察里已有文件内容 → 写正确版（repairer/单 Agent）
        if "def add" in prompt and has_write:
            call = ToolCall(id="c2", name="write_file",
                            arguments={"path": "calc.py", "content": _CORRECT_CALC})
            return self._resp("写入修复版", [call])
        # locator（无写工具）看到文件内容即止：交报告
        if "def add" in prompt and not has_write:
            return self._resp("已确认根因，交报告")
        # 初诊/指令阶段：先读目标文件
        call = ToolCall(id="c1", name="read_file", arguments={"path": "calc.py"})
        return self._resp("读取目标文件", [call])

    def _structured(self, prompt: str) -> ChatResponse:
        """结构化输出分支：按提示词身份路由（规划/反思/报告/派活/基线）。

        路由顺序必须「角色标记先于主管」：三份角色提示词里都含
        「# 主管指令」段，若先判「主管」会把报告请求误判成派活决策。

        Args:
            prompt: 结构化输出提示词（按身份关键词路由）。

        Returns:
            对应身份的 JSON 文本响应。
        """
        if "规划器" in prompt:
            return self._resp(json.dumps(
                {"steps": ["读 calc.py", "写正确实现", "跑测试"],
                 "rationale": "traceback 指向 add()"}, ensure_ascii=False))
        if "反思器" in prompt:
            return self._resp(json.dumps(
                {"analysis": "推进中", "next_action": "继续", "should_replan": False},
                ensure_ascii=False))
        # 角色报告优先于主管路由（见 docstring 的顺序警告）
        if "定位员" in prompt:
            return self._resp(_report_json("locator"))
        if "修复员" in prompt:
            return self._resp(_report_json("repairer"))
        if "审查员" in prompt:
            return self._resp(_report_json("critic"))
        if "主管" in prompt:
            # 派活推进：locator → repairer → critic → FINISH（按已交报告判断）
            if "角色: locator" not in prompt:
                return self._resp(_dispatch_json("locator", "定位 add() 的缺陷根因"))
            if "角色: repairer" not in prompt:
                return self._resp(_dispatch_json("repairer", "修复 calc.py 并跑测试"))
            if "verdict: approve" not in prompt:
                return self._resp(_dispatch_json("critic", "审查补丁"))
            return self._resp(_dispatch_json("FINISH", "测试通过且 critic 裁决 approve"))
        if "代码修复助手" in prompt:
            # single_shot 基线：直答正确文件
            return self._resp(json.dumps(
                {"patches": [{"file": "calc.py", "content": _CORRECT_CALC}]},
                ensure_ascii=False))
        # 兜底：反思式 JSON（防止未知提示词炸管道）
        return self._resp(json.dumps(
            {"analysis": "未知上下文", "next_action": "继续", "should_replan": False}))

    @staticmethod
    def _resp(content: str, tool_calls: list[ToolCall] | None = None) -> ChatResponse:
        """构造统一响应（固定 usage 便于成本口径稳定）。

        Args:
            content: 文本内容。
            tool_calls: 工具调用列表（decide 阶段）。

        Returns:
            model=oracle-llm、usage=100/50 的 ChatResponse。
        """
        return ChatResponse(
            content=content, tool_calls=tool_calls or [], model="oracle-llm",
            usage={"prompt_tokens": 100, "completion_tokens": 50})


def main() -> None:
    """生成样例报告到 eval/report.sample.{json,md}（快照副本驱动）。

    Args:
        无（脚本入口；路径内建于常量）。

    Returns:
        无（写 report.sample.json/md + 控制台摘要）。

    Side Effects:
        写 t001 源仓库为 buggy 版、生成快照副本并驱动四模式跑批。
    """
    # 快照隔离已内建于 harness：Agent 在副本上干活、原始仓库零改动。
    # 这里只需保证「源」仓库处于 buggy 状态（历史 Run 可能修过它）。
    (_T001_REPO / "calc.py").write_text(_BUGGY_CALC, encoding="utf-8")
    subset_path = PROJECT_ROOT / "eval" / "benchmarks" / "tasks.sample.jsonl"
    # 子集 bench：只含 t001（相对 repo 路径与主 tasks.jsonl 同基目录，可解析）
    subset_path.write_text(
        json.dumps({
            "task_id": "t001",
            "repo": "repos/repo_001_add_off_by_one",
            "test_command": "python -m pytest -q .",
            "description": "修复 add() 的运算符错误",
            "bug_type": "off_by_one",
            "expected_files": ["calc.py"],
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    settings = load_settings(str(PROJECT_ROOT / "config" / "settings.yaml"))
    settings.graph.checkpointer = "memory"  # 样例跑批无需持久化档案
    harness = EvalHarness(settings, llm=OracleLLM(), verbose=False)
    report = harness.run(str(subset_path), baseline="single_shot")

    data = report.to_dict()
    data["sample_note"] = (
        "OracleLLM 驱动的管道演示样例（任务子集={t001}），非真实 LLM 评估结论；"
        "真实评估：codefix eval --bench eval/benchmarks/tasks.jsonl --baseline single_shot"
    )
    (PROJECT_ROOT / "eval" / "report.sample.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = _BANNER + "\n\n" + report.to_markdown()
    (PROJECT_ROOT / "eval" / "report.sample.md").write_text(markdown, encoding="utf-8")
    print("样例报告已生成：eval/report.sample.json / eval/report.sample.md")
    print(f"  pass@1(演示值): {report.pass_at_1:.0%}｜模式: {report.mode}")
    for name, block in report.modes.items():
        print(f"  {name}: pass@1={block['pass_at_1']:.0%} avg_steps={block['avg_steps']:.0f}")


if __name__ == "__main__":
    main()
