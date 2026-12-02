"""Streamlit Dashboard：六页可视化控制台（规格 §8.14）。

架构位置：本模块属于展示层（dashboard/），上游是 `streamlit run` 的最终
用户；下游是 core/settings.py（load_settings 只读配置）、core/agents/
roles.py（ROLE_TOOLS 角色矩阵常量）、store/ 的 RunStore / TraceStore
（只读查询 + Approvals 页的 resolve_approval 审批写回），以及 codefix
CLI 子进程（Runs 页「新任务」表单经 subprocess.Popen 委托 `codefix run`）。

依赖边界：允许依赖 streamlit / plotly / 标准库与上述只读接口；禁止导入
core/runner.py、core/graph.py、llm/、tools/、sandbox/ 等任何 Agent 业务
实现——Dashboard 不得内联 Agent 业务逻辑（规格 §8.14 约束），启动任务、
调用 LLM、执行工具一律由 CLI 子进程完成。

关键概念：
    - 「rerun 模型」：Streamlit 每次用户交互（点按钮 / 切页面）都会把本
      脚本从头到尾重新执行一遍；因此 RunStore 连接必须「短开短关」
      （每次渲染 with 打开、finally close），缓存长连接既无收益又占
      SQLite 文件锁。
    - 「只读 + 审批写回」：六页中仅 Approvals 页允许写库
      （resolve_approval）；其余页面全部只读，Dashboard 永不与 Agent
      Runner 争抢写路径（规格 §8.14 约束）。
    - 「事件流优先」：Run Detail 页先 TraceStore.replay 重建轨迹（含角色
      归属 agent 字段），事件文件缺失或为空时降级读 steps 表（§13.2）。
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from codefix.core.agents.roles import ROLE_TOOLS
from codefix.core.settings import ConfigError, Settings, load_settings
from codefix.core.types import Step
from codefix.store import RunStore, TraceStore

# 必须是第一个 Streamlit 命令：页面标题 + 宽布局（规格 §8.14 实现要点）
st.set_page_config(page_title="CodeFix Agent Dashboard", layout="wide")

# 侧边栏页面顺序 = 规格 §8.14 六页表格原顺序
_PAGES: list[str] = ["Runs", "Run Detail", "Diff", "Approvals", "Evaluation", "Overview"]

# 每页顶部中文职责说明（st.caption 渲染，让首次使用者知道每页看什么）
_PAGE_CAPTIONS: dict[str, str] = {
    "Runs": (
        "Runs 页：列出历史 Run（状态/步数/耗时/成本/模式），并提供「新任务」表单——"
        "由 codefix CLI 子进程非阻塞执行。"
    ),
    "Run Detail": (
        "Run Detail 页：轨迹时间线——优先事件流回放（含角色归属），缺失降级读 steps 表；"
        "按 agent 角色着色分组、逐步展开。"
    ),
    "Diff": "Diff 页：渲染选中 Run 的全部补丁 unified diff（st.code 语法高亮）。",
    "Approvals": (
        "Approvals 页：列出 PENDING 审批单，通过/拒绝写回数据库"
        "（六页中唯一允许写库的操作）。"
    ),
    "Evaluation": (
        "Evaluation 页：读取 report.json，展示评估指标与四模式对比表及 pass@1 柱状图（plotly）。"
    ),
    "Overview": (
        "Overview 页：展示当前配置（模型/预算/图/沙箱）与 multiagent 角色工具矩阵。"
    ),
}

# agent 角色着色映射（Run Detail 时间线分组标题用；空串 = 单 Agent 模式无归属）
_AGENT_DOTS: dict[str, str] = {
    "locator": "🔵",  # 蓝：定位员
    "repairer": "🟢",  # 绿：修复员
    "critic": "🟠",  # 橙：审查员
    "supervisor": "🟣",  # 紫：主管
    "": "⚪",  # 灰：单 Agent 模式 / 无角色归属
}

# 角色中文名（时间线分组标题用）
_ROLE_LABELS: dict[str, str] = {
    "supervisor": "主管（supervisor）",
    "locator": "定位员（locator）",
    "repairer": "修复员（repairer）",
    "critic": "审查员（critic）",
    "": "单 Agent 模式（无角色）",
}

# 四模式对比的规范展示顺序（§8.12：single_shot 来自 report 的 baseline 块）
_FOUR_MODES: list[str] = ["single_shot", "react", "plan_execute", "multiagent"]


# ───────────────────────────── 通用辅助 ─────────────────────────────


def _load_settings_safe() -> Settings | None:
    """加载配置，失败时渲染错误并返回 None。

    总述：main 在每次 rerun 的最开始调用本函数拿 Settings，六页共享同一份
    配置对象；配置坏掉时整站无数据可看，这里只报错不猜默认值。

    Args:
        无参数（配置路径由 load_settings 按默认规则解析）。

    Returns:
        填充完毕的 Settings 实例；配置文件损坏/不存在（显式指定时）返回
        None，调用方据 None 调用 st.stop 终止本次渲染。

    Side Effects:
        配置错误时向页面渲染 st.error；load_settings 内部可能加载工作目录
        .env（把密钥注入进程环境变量，但不展示任何密钥内容）。
    """
    try:
        return load_settings()
    except ConfigError as exc:
        # 配置错误对应 CLI 退出码 2 场景：Dashboard 如实报错而非静默兜底
        st.error(f"配置加载失败: {exc}")
        return None


@contextmanager
def _open_run_store(settings: Settings) -> Iterator[RunStore]:
    """短开短关的 RunStore 连接上下文（规格 §8.14 实现要点）。

    总述：所有页面访问 SQLite 一律经本上下文——进入时打开连接、退出时
    finally close，杜绝跨渲染缓存长连接（Streamlit rerun 模型下长连接
    只会占 SQLite 文件锁，没有复用价值）。

    Args:
        settings: 已加载的配置；数据库路径取 settings.db_path()。

    Yields:
        就绪的 RunStore 实例（已建表、已开 WAL）。

    Returns:
        无（生成器函数——@contextmanager 包装后调用返回上下文管理器，
        RunStore 实例经上方 Yields 交付，本体不直接 return 值）。

    Raises:
        sqlite3.Error: 连接或建表失败（磁盘不可写等），由调用方页面降级。

    Side Effects:
        创建数据库文件与父目录（RunStore.__init__ 行为，幂等）；
        退出时关闭连接释放文件锁。
    """
    store = RunStore(settings.db_path())
    try:
        yield store
    finally:
        # finally 保证异常路径也关连接：渲染函数里的 return / st.stop 都会走到这里
        store.close()


def _select_run_id(settings: Settings) -> str | None:
    """渲染 Run 下拉选择器，返回选中的 run_id。

    总述：Run Detail / Diff 两页共用；选项文案带模式与状态便于人眼区分。

    Args:
        settings: 已加载的配置（用于打开 RunStore）。

    Returns:
        选中的 run_id；没有任何 Run 记录时返回 None（调用方直接结束渲染）。
    """
    with _open_run_store(settings) as store:
        runs = store.list_runs(limit=200)
    # 无记录时给引导提示而不是空下拉框
    if not runs:
        st.info("暂无 Run 记录——先在 Runs 页提交「新任务」。")
        return None
    # run_id → 展示文案（run_id 本身是纯十六进制串，不会包含分隔符）
    labels: dict[str, str] = {
        r["run_id"]: f"{r['run_id']} · {r.get('mode', '?')} · {r.get('status', '?')}"
        for r in runs
    }
    return st.selectbox("选择 Run", list(labels), format_func=lambda rid: labels[rid])


def _normalize_steps(steps: list[Step] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把事件流回放的 Step 与降级路径的 dict 统一为 dict 列表。

    总述：Run Detail 页的数据可能来自两条轨道——TraceStore.replay 给
    Step dataclass，RunStore.get_steps 给 dict；本函数统一成 dict 供渲染
    函数按 .get 取字段，渲染层不必感知数据来源。

    Args:
        steps: replay 重建的 Step 列表或 get_steps 的 dict 列表。

    Returns:
        dict 列表（Step 经 asdict 展开；dict 浅拷贝原样保留）。
    """
    rows: list[dict[str, Any]] = []
    for s in steps:
        # dataclass → asdict 展开；dict → 拷贝一份避免原地改动污染调用方
        rows.append(asdict(s) if isinstance(s, Step) else dict(s))
    return rows


def _fmt_duration(ms: Any) -> str:
    """毫秒 → 人类可读秒；None（Run 未结算）显示占位符。

    Args:
        ms: duration_ms 字段值（int 或 None）。

    Returns:
        形如 "12.3s" 的字符串；None 时返回 "—"。
    """
    # None 表示 Run 还在 RUNNING、尚未落结算字段
    if ms is None:
        return "—"
    return f"{int(ms) / 1000:.1f}s"


def _fmt_cost(cost: Any, symbol: str = "¥") -> str:
    """成本浮点 → 带币种符号的字符串；None（未结算）显示占位符。

    Args:
        cost: cost_usd 字段值（float 或 None；历史字段名保留，币种按
            settings.llm.currency 解释，默认人民币 ¥）。
        symbol: 币种显示符号（默认 ¥；由调用方传 settings 的符号）。

    Returns:
        形如 "¥0.0012" 的字符串；None 时返回 "—"。
    """
    if cost is None:
        return "—"
    return f"{symbol}{float(cost):.4f}"


def _fmt_started_at(created_at: Any) -> str:
    """runs 表 created_at（ISO 带微秒/时区）→ 本地可读时间点。

    Args:
        created_at: ISO 8601 时间戳字符串（如 2026-12-02T09:28:32.210832+08:00）。

    Returns:
        "2026-12-02 09:28:32" 形式；空值/坏值原样返回（防炸渲染）。
    """
    if not created_at:
        return "—"
    text = str(created_at)
    try:
        return text[:19].replace("T", " ")
    except Exception:  # noqa: BLE001 - 纯字符串切片不会抛，防御性兜底
        return text


def _fmt_repo(repo: Any) -> str:
    """runs 表 repo（快照工作区全路径）→ 有意义的短名。

    Args:
        repo: 仓库/工作区路径字符串（如 …\\eval-20261202\\t008_react）。

    Returns:
        路径末段（任务/工作区名，如 "t008_react"）；空值显示 "—"。
        快照隔离后 repo 列记录的是工作区副本路径，全路径又长又含系统
        临时目录——末段即「任务 ID × 模式」，对人才有意义。
    """
    if not repo:
        return "—"
    text = str(repo).replace("\\", "/").rstrip("/")
    return text.rsplit("/", 1)[-1]


def _fmt_tokens(prompt: Any, completion: Any) -> str:
    """runs 表 prompt/completion tokens → 总量展示（千分位）。

    Args:
        prompt: prompt_tokens 字段值（int 或 None——RUNNING 未结算）。
        completion: completion_tokens 字段值。

    Returns:
        "13,916" 形式的总量；任一为 None（未结算）显示 "—"。
    """
    if prompt is None or completion is None:
        return "—"
    return f"{int(prompt) + int(completion):,}"


def _fmt_success(value: Any) -> str:
    """success 列（0/1/NULL）→ 展示符号。

    Args:
        value: runs 表 success 字段值。

    Returns:
        "✓" 成功 / "✗" 失败 / "—" 未结算（RUNNING 时该列为 NULL）。
    """
    if value is None:
        return "—"
    return "✓" if value else "✗"


# ───────────────────────────── Runs 页 ─────────────────────────────


def _launch_run(repo: str, test_cmd: str, desc: str, mode: str) -> None:
    """非阻塞启动一次 `codefix run` 子进程并展示状态块。

    总述：Runs 页「新任务」表单的提交出口。Dashboard 不得内联 Agent 业务
    逻辑（规格 §8.14），所以这里只 spawn 一个 CLI 子进程（.venv 里的
    python -m codefix.cli.main）——任务事实由子进程自己落 SQLite 与事件
    流，Dashboard 靠后续 rerun 轮询数据库看进度。

    Args:
        repo: 目标仓库路径（--repo）。
        test_cmd: 失败测试命令（--test）。
        desc: 可选 Issue 描述（--desc）；空串时不传该参数。
        mode: 运行模式（--mode，react | plan_execute | multiagent）。

    Returns:
        无（渲染 st.status 状态块即结束）。

    Raises:
        OSError: 子进程启动失败（解释器路径不存在等），由 Streamlit
            显示为页面异常。

    Side Effects:
        spawn 一个 python 子进程（stdout/stderr 丢弃——不接管管道，避免
        子进程阻塞 Streamlit 主进程）；向页面渲染 st.status。
    """
    # 用 sys.executable 保证与运行 Dashboard 的是同一个 .venv 解释器
    cmd: list[str] = [
        sys.executable,
        "-m",
        "codefix.cli.main",
        "run",
        "--repo",
        repo,
        "--test",
        test_cmd,
        "--mode",
        mode,
    ]
    if desc:
        cmd += ["--desc", desc]
    # DEVNULL：不建 stdio 管道（管道缓冲写满会卡死双方）；进度走数据库不走 stdout。
    # cwd 显式取当前目录：子进程的 ./data/runs.db 相对路径才与 Dashboard 一致。
    proc = subprocess.Popen(
        cmd,
        cwd=str(Path.cwd()),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    with st.status(f"新任务已启动（pid={proc.pid}）", state="complete", expanded=True):
        st.code(" ".join(cmd), language="bash")
        st.caption("任务在后台子进程执行；回 Runs 页刷新即可看到新 Run（RUNNING 状态）。")


def render_runs(settings: Settings) -> None:
    """Runs 页：历史 Run 列表 + 「新任务」启动表单。

    总述：规格 §8.14 六页之一。列表来自 runs 表（短开短关只读）；表单
    提交后经 subprocess 非阻塞启动 `codefix run`（业务逻辑零内联）。

    Args:
        settings: 已加载的配置（db 路径 + 默认模式）。

    Returns:
        无（整页渲染）。

    Side Effects:
        只读 SQLite（list_runs）；表单提交时 spawn CLI 子进程。
    """
    st.subheader("历史 Run")
    with _open_run_store(settings) as store:
        runs = store.list_runs(limit=200)
    # 空库是首次使用的常态：给引导而非空表
    if not runs:
        st.info("暂无 Run 记录——用下方「新任务」表单启动第一个任务。")
    else:
        rows: list[dict[str, Any]] = [
            {
                "run_id": r["run_id"],
                "开始时间": _fmt_started_at(r.get("created_at")),
                "模式": r.get("mode", ""),
                "状态": r.get("status", ""),
                "成功": _fmt_success(r.get("success")),
                "步数": r.get("steps") if r.get("steps") is not None else "—",
                "tokens": _fmt_tokens(r.get("prompt_tokens"), r.get("completion_tokens")),
                "耗时": _fmt_duration(r.get("duration_ms")),
                "成本": _fmt_cost(
                    r.get("cost_usd"), settings.llm.currency_symbol
                ),
                "任务/工作区": _fmt_repo(r.get("repo")),
            }
            for r in runs
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption(
            f"数据源：runs 表（{settings.db_path()}），按创建时间倒序，最多 200 条。"
            "「任务/工作区」列为快照副本名（任务 ID × 模式）；全路径见 Run Detail 页。"
        )

    st.divider()
    st.subheader("新任务")
    with st.form("new-task-form"):
        repo = st.text_input("仓库路径（--repo）", placeholder="目标仓库路径")
        test_cmd = st.text_input("失败测试命令（--test）", placeholder="pytest -x tests/...")
        desc = st.text_input("Issue 描述（--desc，可选）", value="")
        opts: list[str] = ["react", "plan_execute", "multiagent"]
        # 默认选中配置里的默认模式（settings.agent.mode，规格 §9 agent 节）
        default_mode = settings.agent.mode if settings.agent.mode in opts else opts[1]
        mode = st.selectbox("运行模式（--mode）", opts, index=opts.index(default_mode))
        submitted = st.form_submit_button("🚀 启动新任务（后台子进程）")
    # form_submit_button 返回 True 才处理：表单内按钮不触发整页 rerun
    if submitted:
        if not repo.strip() or not test_cmd.strip():
            # 两项必填：缺了 CLI 会在启动早期失败，提前在前端拦下更友好
            st.error("仓库路径与测试命令必填。")
        else:
            _launch_run(repo.strip(), test_cmd.strip(), desc.strip(), mode)


# ───────────────────────────── Run Detail 页 ─────────────────────────────


def _render_step_row(row: dict[str, Any]) -> None:
    """渲染轨迹时间线中的一步（st.expander 逐步展开）。

    总述：Run Detail 页时间线的原子渲染单元：expander 标题含步号/节点/
    工具与成败符号，展开后看 Thought / Action / Observation 三段。

    Args:
        row: _normalize_steps 产出的单步 dict（字段语义见 Step 模型）。

    Returns:
        无（渲染一个 expander）。

    Side Effects:
        无（纯渲染）。
    """
    ok = bool(row.get("ok", True))
    state = str(row.get("state", ""))
    tool = str(row.get("tool", "") or "")
    idx = row.get("idx", "?")
    # 标题三段：步号 + 节点名（+ 工具名，仅工具步）+ 成败符号
    title = f"#{idx} · {state}" + (f" · {tool}" if tool else "") + (" · ✅" if ok else " · ❌")
    with st.expander(title, expanded=False):
        st.caption(f"耗时 {row.get('elapsed_ms', 0)}ms · tokens {row.get('tokens', 0)}")
        thought = str(row.get("thought", "") or "")
        if thought:
            # blockquote 逐行加前缀：多行 thought 也能完整保持在引用块里
            st.markdown("> " + thought.replace("\n", "\n> "))
        args = row.get("args", {})
        if tool and isinstance(args, dict):
            st.code(f"{tool}({json.dumps(args, ensure_ascii=False)})", language="python")
        observation = str(row.get("observation", "") or "")
        st.text(observation if observation else "（无观察输出）")


def render_run_detail(settings: Settings) -> None:
    """Run Detail 页：轨迹时间线（按 agent 角色着色分组、逐步展开）。

    总述：规格 §8.14 六页之一。数据优先 TraceStore.replay（事件流重建，
    含角色归属 agent 字段）；replay 为空时降级 RunStore.get_steps
    （§13.2 降级约定，两轨字段语义一致）。

    Args:
        settings: 已加载的配置（db 路径 + traces 目录）。

    Returns:
        无（整页渲染）。

    Side Effects:
        只读 SQLite 与事件流 JSONL（TraceStore 构造可能创建 traces 目录）。
    """
    run_id = _select_run_id(settings)
    if run_id is None:
        return
    # Run 头信息（repo / 测试命令 / 状态 / 成本），来自 runs 表
    try:
        with _open_run_store(settings) as store:
            info = store.get_run(run_id)
    except KeyError:
        # Run 在选完之后被并发删除：如实提示而非渲染半页
        st.error(f"Run 不存在: {run_id}")
        return
    task = info.get("task", {}) or {}
    steps_value = info.get("steps")
    steps_text = steps_value if steps_value is not None else "—"
    tokens_text = _fmt_tokens(info.get("prompt_tokens"), info.get("completion_tokens"))
    meta_lines = [
        f"- 状态: **{info.get('status', '?')}** · 模式: `{info.get('mode', '?')}`",
        f"- 仓库: `{info.get('repo', '')}`",
        f"- 测试命令: `{task.get('test_command', '')}`",
        f"- 开始时间: {_fmt_started_at(info.get('created_at'))}"
        f" · 耗时: {_fmt_duration(info.get('duration_ms'))}",
        f"- 步数: {steps_text} · tokens: {tokens_text} · 成本: "
        f"{_fmt_cost(info.get('cost_usd'), settings.llm.currency_symbol)}（估算）",
    ]
    if task.get("description"):
        meta_lines.append(f"- Issue 描述: {task['description']}")
    st.markdown("\n".join(meta_lines))

    # 第一轨：事件流回放（含角色归属；replay 文件缺失/无 tool_result 时返回空）
    trace = TraceStore(settings.traces_dir())
    steps: list[Step] | list[dict[str, Any]] = trace.replay(run_id)
    source_note = "回放源：`.events.jsonl` 事件流（含角色归属）"
    if not steps:
        # 降级路径（§13.2）：事件文件缺失 → 读 steps 表人读摘要
        with _open_run_store(settings) as store:
            try:
                steps = store.get_steps(run_id)
            except KeyError:
                steps = []
        source_note = "回放源：steps 表（降级——事件流缺失或尚无 tool_result 事件）"
    st.caption(source_note)

    rows = _normalize_steps(steps)
    if not rows:
        st.info("该 Run 暂无轨迹步（可能仍在 RUNNING 初期）。")
        return
    # 时间线：按 agent 角色分段——角色切换时渲染彩色分组标题
    last_agent: str | None = None
    for row in rows:
        agent = str(row.get("agent", "") or "")
        if agent != last_agent:
            # 着色约定：locator 蓝 / repairer 绿 / critic 橙 / supervisor 紫 / 空 灰
            dot = _AGENT_DOTS.get(agent, "⚪")
            label = _ROLE_LABELS.get(agent, agent)
            st.markdown(f"### {dot} {label}")
            last_agent = agent
        _render_step_row(row)


# ───────────────────────────── Diff 页 ─────────────────────────────


def render_diff(settings: Settings) -> None:
    """Diff 页：选中 Run 的全部补丁 unified diff 语法高亮。

    总述：规格 §8.14 六页之一。数据来自 patches 表（每 Run 可有多行，
    同一文件迭代修复也各占一行）；渲染用 st.code(language="diff")。

    Args:
        settings: 已加载的配置（db 路径）。

    Returns:
        无（整页渲染）。

    Side Effects:
        只读 SQLite（get_patches）。
    """
    run_id = _select_run_id(settings)
    if run_id is None:
        return
    try:
        with _open_run_store(settings) as store:
            patches = store.get_patches(run_id)
    except KeyError:
        st.error(f"Run 不存在: {run_id}")
        return
    if not patches:
        st.info("该 Run 没有补丁记录（未调用 apply_patch / write_file，或均未成功）。")
        return
    for p in patches:
        st.subheader(f"📄 {p.get('file', '?')}（步 #{p.get('idx', '?')}）")
        # st.code + language="diff"：Streamlit 内置 diff 语法高亮（§8.14 表格要求）
        st.code(str(p.get("diff", "")), language="diff")


# ───────────────────────────── Approvals 页 ─────────────────────────────


def _resolve_approval(settings: Settings, run_id: str, idx: int, approved: bool) -> bool:
    """把一单审批决策写回数据库（by="dashboard"）。

    总述：Approvals 页通过/拒绝按钮的落库出口——六页中唯一写库操作；
    决策写回后 AgentRunner 侧的审批闸门读取状态恢复图执行（§8.9）。

    Args:
        settings: 已加载的配置（db 路径）。
        run_id: 审批单所属 Run。
        idx: 审批单步号（approvals 表联合主键的一半）。
        approved: True→APPROVED / False→REJECTED。

    Returns:
        成功 True；审批单不存在（已被其它端决策/删除）False——此时调用方
        不 rerun，让错误信息停留在页面上。

    Side Effects:
        更新 approvals 行的 status / decided_by / decided_at；成功时弹 toast。
    """
    try:
        with _open_run_store(settings) as store:
            store.resolve_approval(run_id, idx, approved, by="dashboard")
    except KeyError:
        # 查无此单：不是错误流程而是并发状态变化，如实提示即可
        st.error(f"审批单不存在: {run_id}#{idx}（可能已被其它端决策，刷新后消失）。")
        return False
    st.toast(f"已{'通过' if approved else '拒绝'}审批 {run_id}#{idx}（by=dashboard）")
    return True


def render_approvals(settings: Settings) -> None:
    """Approvals 页：PENDING 审批单列表 + 通过/拒绝决策写回。

    总述：规格 §8.14 六页之一，也是六页中唯一允许写库的页面
    （get_pending_approvals 读 + resolve_approval 写）。

    Args:
        settings: 已加载的配置（db 路径）。

    Returns:
        无（整页渲染）。

    Side Effects:
        只读 SQLite（get_pending_approvals）；点按钮时写库并整页 rerun
        （PENDING 列表立刻移除已决策项）。
    """
    with _open_run_store(settings) as store:
        pending = store.get_pending_approvals()
    if not pending:
        st.success("✅ 当前没有 PENDING 审批单。")
        return
    for a in pending:
        run_id = str(a.get("run_id", ""))
        idx = int(a.get("idx", 0))
        with st.container(border=True):
            st.markdown(f"**{run_id} · 审批单 #{idx}** · 工具 `{a.get('tool', '')}`")
            st.json(a.get("args", {}) or {})
            col_ok, col_no = st.columns(2)
            # 按钮键含 (run_id, idx)：同一页多单并存时 Streamlit 需唯一键区分
            if col_ok.button("✅ 通过", key=f"approve-{run_id}-{idx}", type="primary"):
                if _resolve_approval(settings, run_id, idx, True):
                    st.rerun()
            if col_no.button("❌ 拒绝", key=f"reject-{run_id}-{idx}"):
                if _resolve_approval(settings, run_id, idx, False):
                    st.rerun()


# ───────────────────────────── Evaluation 页 ─────────────────────────────


def render_evaluation(settings: Settings) -> None:
    """Evaluation 页：report.json 指标 + 四模式对比表 + pass@1 柱状图。

    总述：规格 §8.14 六页之一。report.json 由 `codefix eval --report
    <prefix>` 产出（EvalReport.to_dict 的序列化）；路径可用文本框改，
    默认工作目录 ./report.json；文件缺失给友好引导而非报错。

    Args:
        settings: 已加载的配置（本页当前只用于统一签名，不读库）。

    Returns:
        无（整页渲染）。

    Side Effects:
        只读报告文件；渲染 plotly 柱状图（浏览器端绘制）。
    """
    # 报告选择器：自动扫描工作目录的 report*.json（含不同前缀的历史报告），
    # 默认展示**最新**一份（按修改时间倒序）；另保留自定义路径输入兜底。
    # 实测动机：重跑评估换前缀（--report report_v2）保留旧报告后，看板
    # 需要能在多份报告间切换对比。
    candidates = sorted(
        Path.cwd().glob("report*.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    # 样例报告也在可选清单里（明确标注是演示数据，防误当真实结论）
    sample = Path("eval/report.sample.json")
    if sample.exists():
        candidates.append(sample)
    if not candidates:
        st.info(
            "未找到任何 `report*.json`。请先在项目根目录运行："
            "`codefix eval --bench <tasks.jsonl> --baseline single_shot --report report`。"
        )
        return
    labels = {str(p): f"{p}（最新）" if i == 0 else str(p) for i, p in enumerate(candidates)}
    if str(sample) in labels:
        labels[str(sample)] = f"{sample}（OracleLLM 演示样例，非真实结论）"
    chosen = st.selectbox(
        "选择评估报告（默认最新）",
        options=list(labels.keys()),
        format_func=lambda key: labels.get(key, key),
        index=0,
    )
    path = Path(chosen)
    if not path.exists():
        st.error(f"报告文件不存在: {path}")
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"报告读取/解析失败: {exc}")
        return
    if not isinstance(report, dict):
        st.error("报告顶层应为 JSON 对象（EvalReport.to_dict 的输出）。")
        return
    # 报告生成时间：区分「这是哪一轮跑的」的关键标注
    stamp = path.stat().st_mtime
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(stamp))
    st.caption(f"当前展示: `{path}` · 生成于 {when}")

    # 顶层汇总指标（§11.4：pass@1 / 步数 / 成本为核心）
    cols = st.columns(5)
    cols[0].metric("任务总数", str(report.get("total", 0)))
    cols[1].metric("通过", str(report.get("passed", 0)))
    cols[2].metric("pass@1", f"{float(report.get('pass_at_1', 0.0)):.1%}")
    cols[3].metric("平均步数", f"{float(report.get('avg_steps', 0.0)):.1f}")
    cols[4].metric(
        "平均成本", f"{settings.llm.currency_symbol}{float(report.get('avg_cost_usd', 0.0)):.4f}"
    )

    # 四模式对比块：single_shot（baseline）优先 + 三种 Agent 模式按规范顺序
    blocks: list[tuple[str, dict[str, Any]]] = []
    baseline = report.get("baseline")
    if isinstance(baseline, dict) and baseline:
        blocks.append(("single_shot", baseline))
    modes = report.get("modes")
    if isinstance(modes, dict):
        for name in _FOUR_MODES[1:]:
            if name in modes:
                blocks.append((name, modes[name]))
        # 防御：modes 里出现规范名以外的模式也照样展示，不静默丢弃
        for name, block in modes.items():
            if name not in _FOUR_MODES and isinstance(block, dict):
                blocks.append((str(name), block))

    if not blocks:
        st.warning("报告中没有可对比的模式块（modes/baseline 为空）。")
    else:
        st.subheader("四模式对比")
        st.table(
            [
                {
                    "模式": name,
                    "pass@1": f"{float(b.get('pass_at_1', 0.0)):.1%}",
                    "avg_steps": f"{float(b.get('avg_steps', 0.0)):.1f}",
                    "avg_tokens": f"{float(b.get('avg_tokens', 0.0)):.0f}",
                    "avg_cost": (
                        f"{settings.llm.currency_symbol}"
                        f"{float(b.get('avg_cost_usd', 0.0)):.4f}"
                    ),
                    "avg_duration_ms": f"{float(b.get('avg_duration_ms', 0.0)):.0f}ms",
                }
                for name, b in blocks
            ]
        )
        # plotly 柱状图：pass@1 按模式（§8.14 表格要求）
        fig = go.Figure(
            go.Bar(
                x=[name for name, _ in blocks],
                y=[float(b.get("pass_at_1", 0.0)) for _, b in blocks],
                text=[f"{float(b.get('pass_at_1', 0.0)):.1%}" for _, b in blocks],
                textposition="auto",
            )
        )
        fig.update_layout(
            title="pass@1 按模式",
            yaxis_tickformat=".0%",
            yaxis_range=[0, 1],
        )
        st.plotly_chart(fig, use_container_width=True)

    # 失败分类明细（§11.4：五类失败，含 run_id 便于回放定位）
    failures = report.get("failures") or []
    if failures:
        st.subheader("失败任务明细")
        st.table(
            [
                {
                    "task_id": fail.get("task_id", ""),
                    "模式": fail.get("mode", ""),
                    "分类": fail.get("category", ""),
                    "run_id": fail.get("run_id", ""),
                }
                for fail in failures
                if isinstance(fail, dict)
            ]
        )

    # 同前缀的人读报告（report.md）：存在则折叠展示原文
    md_path = path.with_suffix(".md")
    if md_path.exists():
        with st.expander("report.md（人读报告原文）"):
            st.markdown(md_path.read_text(encoding="utf-8"))


# ───────────────────────────── Overview 页 ─────────────────────────────


def render_overview(settings: Settings) -> None:
    """Overview 页：配置汇总 + multiagent 角色工具矩阵。

    总述：规格 §8.14 六页之一。配置各节关键项来自 load_settings 的
    Settings（llm/agent/graph/guard/agents/sandbox）；角色矩阵来自
    codefix.core.agents.roles.ROLE_TOOLS 常量（§8.2 权限隔离的源头表）。

    Args:
        settings: 已加载的配置（main 已加载好，本页直接读各节）。

    Returns:
        无（整页渲染）。

    Side Effects:
        无（纯只读渲染；settings.resolve_api_key 只判断是否配置，不展示值）。
    """
    s = settings

    st.subheader("模型（llm）")
    # 密钥只显示配置状态，值永不出现在页面上（规格 §12 安全约束）
    api_state = "已配置（值隐藏）" if s.resolve_api_key() else "未配置"
    st.markdown(
        "\n".join(
            [
                f"- provider: `{s.llm.provider}` · model: `{s.llm.model}`",
                f"- base_url: `{s.llm.base_url}`",
                f"- temperature: `{s.llm.temperature}` · max_tokens: `{s.llm.max_tokens}`",
                f"- api_key: {api_state}",
            ]
        )
    )

    st.subheader("预算与模式（agent）")
    st.markdown(
        "\n".join(
            [
                f"- 默认模式: `{s.agent.mode}` · 审批: `{s.agent.approval}`",
                f"- 步数上限: `{s.agent.max_steps}` · token 预算: `{s.agent.max_tokens}`",
                f"- 超时: `{s.agent.timeout_seconds}s` · 单条工具输出截断: "
                f"`{s.agent.max_output_chars}` 字符",
            ]
        )
    )

    st.subheader("图装配（graph）")
    st.markdown(
        "\n".join(
            [
                f"- checkpointer: `{s.graph.checkpointer}` · recursion_limit: "
                f"`{s.graph.recursion_limit}`",
                f"- interrupt_on（需人工审批的工具）: `{'、'.join(s.graph.interrupt_on)}`",
            ]
        )
    )

    st.subheader("Guard 与 multiagent 预算（guard / agents）")
    st.markdown(
        "\n".join(
            [
                f"- 测试文件保护策略: `{s.guard.test_file_policy}`",
                f"- supervisor 派活上限: `{s.agents.supervisor_max_hops}`",
                f"- 各角色单次派活步数上限: "
                f"`{json.dumps(s.agents.inner_steps, ensure_ascii=False)}`",
            ]
        )
    )

    st.subheader("沙箱（sandbox）")
    st.markdown(
        "\n".join(
            [
                f"- type: `{s.sandbox.type}` · image: `{s.sandbox.image}` · "
                f"network: `{s.sandbox.network}`",
                f"- docker 不可用回退: `{'允许' if s.sandbox.allow_fallback else '禁止'}` · "
                f"命令超时: `{s.sandbox.command_timeout_seconds}s`",
                f"- 命令白名单: `{'、'.join(s.sandbox.allowed_commands)}`",
                f"- 命令黑名单: `{'、'.join(s.sandbox.denied_commands)}`",
            ]
        )
    )

    st.subheader("存储与端口")
    st.markdown(
        "\n".join(
            [
                f"- 数据库: `{s.db_path()}`",
                f"- 事件流目录: `{s.traces_dir()}`",
                f"- dashboard 端口: `{s.dashboard.port}` · 配置目录: `{s.config_dir}`",
            ]
        )
    )

    # 角色工具矩阵（§8.2）：列 = 全部工具的并集，行 = 角色，✓ 表示该角色可见
    st.subheader("multiagent 角色工具矩阵（权限隔离的源头表）")
    tool_names = sorted({tool for names in ROLE_TOOLS.values() for tool in names})
    matrix: list[dict[str, str]] = []
    for role in ("supervisor", "locator", "repairer", "critic"):
        allowed = ROLE_TOOLS.get(role, [])
        row: dict[str, str] = {"角色": _ROLE_LABELS.get(role, role)}
        for tool in tool_names:
            row[tool] = "✓" if tool in allowed else "—"
        matrix.append(row)
    st.table(matrix)
    st.caption("supervisor 无任何工具——层级强制：主管想干活必须派活（规格 §8.2）。")


# ───────────────────────────── 入口与分发 ─────────────────────────────


# dispatch 字典：页面名 → 渲染函数（统一签名 (Settings) -> None）
_PAGE_RENDERERS: dict[str, Callable[[Settings], None]] = {
    "Runs": render_runs,
    "Run Detail": render_run_detail,
    "Diff": render_diff,
    "Approvals": render_approvals,
    "Evaluation": render_evaluation,
    "Overview": render_overview,
}


def main() -> None:
    """Dashboard 入口：装配配置、渲染侧边栏导航与当前页面。

    总述：streamlit run app.py 时本函数驱动整页——先加载配置（失败则
    st.stop），再渲染标题、侧边栏 radio 切页与页面顶部中文职责 caption，
    最后 dispatch 到对应渲染函数。

    Args:
        无（配置经 load_settings 从 CODEFIX_SETTINGS / 工作目录 yaml 读取）。

    Returns:
        无（渲染即返回；每次用户交互 Streamlit 重新执行本函数）。

    Side Effects:
        读取配置文件与（页面内）SQLite / 事件流 / 报告文件；
        Approvals 页可能写库、Runs 页可能 spawn CLI 子进程。
    """
    settings = _load_settings_safe()
    if settings is None:
        # 配置坏了整站无数据可看：错误信息已渲染，终止本次 rerun
        st.stop()

    st.title("CodeFix Agent Dashboard")
    page = st.sidebar.radio("页面", _PAGES)
    st.sidebar.caption(f"数据库: {settings.db_path()}")
    st.sidebar.caption("任何交互（切页 / 点按钮）都会触发数据自动刷新。")
    # 每页顶部中文职责说明（规格 §8.14 实现要点）
    st.caption(_PAGE_CAPTIONS[page])
    _PAGE_RENDERERS[page](settings)


if __name__ == "__main__":
    # streamlit run app.py 时 __name__ == "__main__"：正常启动并渲染；
    # 被 import 时（静态检查 / 子进程探活）不执行任何渲染逻辑
    main()
