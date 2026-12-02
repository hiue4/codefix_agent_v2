"""评估指标与报告模型（规格 §8.12 EvalReport / §11.4）。

架构位置：本模块位于 eval/ 包，上游是 harness.py（逐任务采集后聚合）与
CLI/dashboard（渲染）；下游仅依赖标准库。

依赖边界：仅依赖标准库 dataclasses/typing；禁止依赖 codefix 包内部实现
（报告是纯数据，保持可独立序列化）。

关键概念：
    - 「pass@1」：每个任务只跑一次、以测试是否通过判定——与温度 0 的
      确定性设定一致，不做多次采样（规格 §11.4 的口径）。
    - 「失败分类」：每条失败任务归入五类之一（no_progress / budget_
      exceeded / wrong_file / test_still_failing / tool_error），分类规则
      见 classify_failure 的分支注释。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvalReport:
    """一次评估的聚合报告（机读 + 人读双出口）。

    关键属性：
        total / passed / pass_at_1: 任务总数 / 通过数 / 通过率。
        avg_*: 通过维度上聚合的平均步数 / token / 成本 / 耗时。
        tool_call_valid_rate: 工具调用（跨全部 Run 的工具步）中参数合法且
            未被 Guard 拒绝的比例。
        approval_rate: 发生过至少一次人工审批的 Run 占比。
        failures: 失败任务清单（含分类与 run_id，便于回放定位）。
        mode: 聚合口径覆盖的模式名（空格分隔）。
        baseline: single_shot 基线指标块（无基线时 None）。
        modes: 分模式指标块 {模式名: {passed, total, pass_at_1, avg_steps,
            avg_tokens, avg_cost_usd, avg_duration_ms}}——四模式对比表数据源。

    生命周期：由 EvalHarness 逐任务聚合构造；纯数据，可 JSON 序列化。
    """

    total: int = 0
    passed: int = 0
    pass_at_1: float = 0.0
    avg_steps: float = 0.0
    avg_tokens: float = 0.0
    avg_cost_usd: float = 0.0
    avg_duration_ms: float = 0.0
    tool_call_valid_rate: float = 0.0
    approval_rate: float = 0.0
    failures: list[dict[str, Any]] = field(default_factory=list)
    mode: str = ""
    baseline: dict[str, Any] | None = None
    modes: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """序列化为机读 dict（report.json 用）。"""
        return {
            "total": self.total,
            "passed": self.passed,
            "pass_at_1": self.pass_at_1,
            "avg_steps": self.avg_steps,
            "avg_tokens": self.avg_tokens,
            "avg_cost_usd": self.avg_cost_usd,
            "avg_duration_ms": self.avg_duration_ms,
            "tool_call_valid_rate": self.tool_call_valid_rate,
            "approval_rate": self.approval_rate,
            "failures": self.failures,
            "mode": self.mode,
            "baseline": self.baseline,
            "modes": self.modes,
        }

    def to_markdown(self, currency_symbol: str = "¥") -> str:
        """渲染人读 markdown（含四模式对比表，规格 §8.12/AC18）。

        Args:
            currency_symbol: 成本显示符号（默认 ¥；调用方按
                settings.llm.currency 传入，历史美元口径已废弃）。

        Returns:
            markdown 文本：汇总指标 + 四模式对比表 + 失败分类明细。
        """
        lines = ["# CodeFix Agent 评估报告", ""]
        lines.append(f"- 任务总数: {self.total}｜通过: {self.passed}｜pass@1: {self.pass_at_1:.1%}")
        lines.append(
            f"- 平均步数: {self.avg_steps:.1f}｜平均 tokens: {self.avg_tokens:.0f}"
            f"｜平均成本: {currency_symbol}{self.avg_cost_usd:.4f}"
            f"｜平均耗时: {self.avg_duration_ms:.0f}ms"
        )
        lines.append(
            f"- 工具调用合法率: {self.tool_call_valid_rate:.1%}"
            f"｜审批触发率: {self.approval_rate:.1%}"
        )
        lines.append("")

        # 四模式对比表：single_shot 基线 + 三种 Agent 模式同台（AC18）
        lines.append("## 四模式对比")
        lines.append("")
        lines.append("| 模式 | pass@1 | avg_steps | avg_tokens | avg_cost | avg_duration_ms |")
        lines.append("|---|---|---|---|---|---|")
        rows: list[tuple[str, dict[str, Any]]] = []
        if self.baseline:
            rows.append(("single_shot", self.baseline))
        for name in ("react", "plan_execute", "multiagent"):
            if name in self.modes:
                rows.append((name, self.modes[name]))
        for name, block in rows:
            lines.append(
                f"| {name} | {block.get('pass_at_1', 0.0):.1%}"
                f" | {block.get('avg_steps', 0.0):.1f}"
                f" | {block.get('avg_tokens', 0.0):.0f}"
                f" | {currency_symbol}{block.get('avg_cost_usd', 0.0):.4f}"
                f" | {block.get('avg_duration_ms', 0.0):.0f}ms |"
            )
        lines.append("")

        # 失败分类明细：每条含 task_id / 分类 / run_id（可回放定位）
        if self.failures:
            lines.append("## 失败分类")
            lines.append("")
            lines.append("| task_id | 模式 | 分类 | run_id |")
            lines.append("|---|---|---|---|")
            for failure in self.failures:
                lines.append(
                    f"| {failure.get('task_id', '')} | {failure.get('mode', '')} "
                    f"| {failure.get('category', '')} | {failure.get('run_id', '')} |"
                )
            lines.append("")
        return "\n".join(lines)


def classify_failure(
    result: Any, task_info: dict[str, Any], store_steps: list[dict[str, Any]]
) -> str:
    """把一次失败的 Run 归入五类失败之一（规格 §11.4）。

    Args:
        result: RunResult（status/success/patches/steps）。
        task_info: 任务行（含 expected_files）。
        store_steps: 该 Run 的 steps 表行（判断工具错误与测试执行史）。

    Returns:
        分类字符串，优先级从高到低：
        budget_exceeded（预算/超时标记）→ tool_error（存在失败工具步且无
        任何测试通过迹象）→ wrong_file（补丁未触及 expected_files）→
        test_still_failing（跑过测试但终态失败）→ no_progress（没有任何
        工具步）。分类互斥、先命中先返回。
    """
    # 预算耗尽的终态标记最优先：它是「没跑完」而不是「修错了」
    if result.status in ("BUDGET_EXCEEDED", "TIMEOUT"):
        return "budget_exceeded"
    # 无任何工具步：Agent 一事无成（LLM 全失败或死循环空转）
    if not any(step.get("tool") for step in store_steps):
        return "no_progress"
    # 有失败的工具步且从未见测试通过：执行质量差。
    # 注意 run_tests 的 ok=False 是「测试未通过」的正常信号（测试即奖励），
    # 不算工具错误——只有其它工具的失败才反映执行质量问题。
    has_failed_tool = any(
        step.get("tool") and step.get("tool") != "run_tests" and not step.get("ok", True)
        for step in store_steps
    )
    ever_test_ok = any(
        step.get("tool") == "run_tests" and step.get("ok") for step in store_steps
    )
    if has_failed_tool and not ever_test_ok:
        return "tool_error"
    # 补丁打在了预期之外的文件（或根本没打补丁）
    expected = set(task_info.get("expected_files", []))
    patched = {str(p.get("file", "")) for p in (result.patches or [])}
    if expected and not (patched & expected):
        return "wrong_file"
    # 兜底：跑了测试、动了预期文件，但最终测试仍失败
    return "test_still_failing"
