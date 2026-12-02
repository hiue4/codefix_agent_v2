"""AgentReport 的校验、回退与渲染（规格 §7.3 / §10.5 / §10.6）。

架构位置：本模块位于 core/agents/ 包，上游是 subagent.py 的 report 节点
（产出报告后调 validate_report 校验）与 supervisor.py（渲染报告块进提示词）；
下游只依赖 core/types.py。

依赖边界：仅依赖标准库与 core/types.py；禁止依赖 llm/、store/、graph。

关键概念：
    - 「报告是唯一跨角色通信载体」：locator 的诊断结论、repairer 的修复
      结果、critic 的裁决都只经 AgentReport 交给 supervisor——防幻觉靠
      evidence 字段，防虚报靠校验兜底（repairer 解析失败时 test_passed
      一律回退 False，宁可失败也不虚报成功，规格 §10.6）。
    - 「必含键」：每个角色的 data 有固定键集合（规格 §7.3 注释）；
      validate_report 负责补默认值与类型收敛。
"""

from __future__ import annotations

from typing import Any

from codefix.core.types import AgentReport

# 各角色 data 必含键（规格 §7.3 注释原文）
_REQUIRED_KEYS: dict[str, list[str]] = {
    "locator": ["suspect_files", "root_cause", "traceback_targets"],
    "repairer": ["patched_files", "test_passed", "test_output_tail"],
    "critic": ["verdict", "reasons", "touched_test_files"],
}


def validate_report(agent: str, data: dict[str, Any] | None) -> dict[str, Any]:
    """校验并补全某角色报告的 data 必含键（§10.6 回退默认值）。

    Args:
        agent: 角色名（locator | repairer | critic）。
        data: report 节点解析出的原始 data dict（可能缺键或类型不对）。

    Returns:
        补全后的 data：locator 的三个列表键收敛为 list[str]；repairer 的
        test_passed 收敛为 bool；critic 的 verdict 非法值收敛为 "reject"
        （保守：拿不准就打回，规格 §8.10.4 的一票否决权语义）。
    """
    data = dict(data or {})
    if agent == "locator":
        data.setdefault("suspect_files", [])
        data.setdefault("root_cause", "")
        data.setdefault("traceback_targets", [])
        data["suspect_files"] = [str(x) for x in _as_list(data["suspect_files"])]
        data["traceback_targets"] = [str(x) for x in _as_list(data["traceback_targets"])]
    elif agent == "repairer":
        data.setdefault("patched_files", [])
        data.setdefault("test_passed", False)  # 宁可失败也不虚报成功（§10.6）
        data.setdefault("test_output_tail", "")
        data["patched_files"] = [str(x) for x in _as_list(data["patched_files"])]
        # test_passed 只信真布尔；字符串 "true"/"yes" 收敛，其余一律 False
        raw_ok = data["test_passed"]
        is_truthy = isinstance(raw_ok, str) and raw_ok.strip().lower() in ("true", "yes", "1")
        data["test_passed"] = raw_ok is True or is_truthy
    elif agent == "critic":
        data.setdefault("verdict", "reject")
        data.setdefault("reasons", [])
        data.setdefault("touched_test_files", False)
        # verdict 只认两个合法值；非法值保守回退 reject（一票否决权）
        if data["verdict"] not in ("approve", "reject"):
            data["verdict"] = "reject"
        data["reasons"] = [str(x) for x in _as_list(data["reasons"])]
        data["touched_test_files"] = bool(data["touched_test_files"])
    return data


def fallback_report(agent: str) -> AgentReport:
    """构造报告解析失败时的规则回退报告（§10.6）。

    Args:
        agent: 角色名。

    Returns:
        status="failed" 的 AgentReport，data 为各角色默认值（repairer 的
        test_passed 回退 False——宁可失败也不虚报成功）。
    """
    return AgentReport(
        agent=agent,
        status="failed",
        summary="报告解析失败（规则回退）",
        data=validate_report(agent, None),
        evidence="",
    )


def enforce_report_consistency(
    agent: str, data: dict[str, Any], steps: list[Any], last_test_ok: bool
) -> tuple[dict[str, Any], str]:
    """报告与内层轨迹对账：repairer 的补丁/测试声明必须有真实执行背书。

    实测教训（两轮评估的 multiagent 失败主因）：repairer 常在报告里声称
    「已修改文件、测试通过」，但内层轨迹里根本没有对应的写工具步或
    run_tests 步——纯模型编造。规格 §10.6 的「宁可失败也不虚报」在此
    落为结构化校验：对不上账的声明一律降级并写明原因。

    Args:
        agent: 角色名（当前仅 repairer 有对账规则——写与测的声明人）。
        data: validate_report 补全后的报告 data。
        steps: 内层轨迹步列表（含 tool/ok 字段）。
        last_test_ok: 内层权威测试信号（run_tests 退出码的唯一记录）。

    Returns:
        (对账后的 data, 说明文本) 二元组；说明为空串表示账实相符。
        任何虚报都将对应字段降级（patched_files 清空 / test_passed 置
        False），说明文本供 summary 引用让 supervisor 与人都看得见。
    """
    if agent != "repairer":
        # locator/critic 的声明没有可对账的执行记录，暂不校验
        return data, ""
    notes: list[str] = []
    corrected = dict(data)
    # 对账项 1：声称打了补丁 → 轨迹必须有成功的写工具步
    if corrected.get("patched_files") and not any(
        getattr(s, "tool", "") in ("apply_patch", "write_file") and getattr(s, "ok", True)
        for s in steps
    ):
        corrected["patched_files"] = []
        corrected["test_passed"] = False
        notes.append(
            "一致性校验：声称修改了文件但内层轨迹无成功的写工具步，"
            "patched_files 判定为虚报已清空"
        )
    # 对账项 2：声称测试通过 → 权威信号 last_test_ok 必须为真
    if corrected.get("test_passed") and not last_test_ok:
        corrected["test_passed"] = False
        notes.append(
            "一致性校验：声称测试通过但内层 run_tests 未通过（或未执行），"
            "test_passed 判定为虚报已降为 False"
        )
    return corrected, "；".join(notes)


def render_reports(reports: list[AgentReport]) -> str:
    """把报告列表渲染为 supervisor 提示词里的文本块（§8.10.1 第 2 步）。

    Args:
        reports: 截至当前的全部报告（按交回顺序）。

    Returns:
        每份报告渲染为「角色/状态/摘要/data/evidence」五段；无报告时输出
        「（尚无报告）」——第一轮派活必然是空列表。
    """
    if not reports:
        return "（尚无报告）"
    blocks: list[str] = []
    for report in reports:
        lines = [
            f"## 角色: {report.agent}（状态: {report.status}）",
            f"摘要: {report.summary}",
        ]
        # data 的键值逐行列出：supervisor 蒸馏 instruction 时按键取用
        for key, value in report.data.items():
            lines.append(f"{key}: {value}")
        if report.evidence:
            lines.append(f"evidence: {report.evidence}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def distill_from_reports(reports: list[AgentReport], *, max_chars: int = 3000) -> str:
    """从报告列表蒸馏一段给下一个子 Agent 的历史摘要（§4.3 第 4 条）。

    Args:
        reports: 全部已交回报告。
        max_chars: 摘要字符预算（超长从最老报告丢起）。

    Returns:
        紧凑摘要：每份报告一行「角色: 关键结论」；repairer 的 test_passed
        与 critic 的 verdict 必含（下一个角色的行为依据）。
    """
    lines: list[str] = []
    for report in reports:
        head = f"{report.agent}: {report.summary}"
        if report.agent == "repairer":
            head += f"｜test_passed={report.data.get('test_passed', False)}"
        elif report.agent == "critic":
            head += f"｜verdict={report.data.get('verdict', '?')}"
        elif report.agent == "locator":
            files = ", ".join(report.data.get("suspect_files", [])[:5])
            head += f"｜嫌疑文件={files}"
        lines.append(head)
    text = "\n".join(lines) or "（无历史摘要）"
    return text[:max_chars]


def _as_list(value: Any) -> list:
    """把任意值收敛为 list（字符串单值包成单元素列表，None 转空列表）。

    Args:
        value: 任意原始值（LLM 输出可能是 str/list/None）。

    Returns:
        list；非 list 非None 值包成 [value]。
    """
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]
