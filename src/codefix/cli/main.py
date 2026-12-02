"""CodeFix CLI：run / runs / eval / mcp 四组命令（规格 §8.13）。

架构位置：本模块位于交互层，上游是终端用户；下游只调用 AgentRunner 与
RunStore/TraceStore 读写（分层约束：交互层不得直接碰 sandbox/，规格 §4.1）。

依赖边界：允许依赖 core/runner.py、core/settings.py、store/ 与 eval/ 的
公开接口；禁止依赖 tools/、sandbox/ 的任何实现（运行命令经 Runner 组装）。

关键概念：
    - 「退出码协议」：0 成功 / 1 任务失败 / 2 配置错误（规格 §8.13）——
      CI 与 EvalHarness 都靠它判断，不得复用其它约定。
    - 「实时输出」：Runner 的 on_update 回调把每个节点增量推给 rich 控制台，
      Thought / Action / Observation 三段式分步展示；multiagent 模式额外
      展示 Supervisor 派活与 AgentReport 摘要。
    - 「事件流回放」：runs replay 优先从 .events.jsonl 重建完整 Step 序列，
      事件文件缺失时降级读 steps 表（规格 §13.2）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from codefix.core.settings import ConfigError, Settings, load_settings
from codefix.core.types import RunResult, Task
from codefix.store import RunStore, TraceStore

app = typer.Typer(
    name="codefix",
    help="CodeFix Agent：测试即奖励的编码修复 Agent。",
    no_args_is_help=True,
)
runs_app = typer.Typer(help="查看历史 Run。")
app.add_typer(runs_app, name="runs")

console = Console()

# 节点名的中文职责说明（§5.3：CLI 展示防裸名误读）
_NODE_LABELS: dict[str, str] = {
    "diagnose": "初诊：先跑一次失败测试构建上下文",
    "plan": "规划：生成修复计划",
    "decide": "决策：LLM 选择工具与参数",
    "guard": "审查：预算/路径/命令/审批四级校验",
    "approval": "审批：危险工具挂起等人工决策",
    "execute": "执行：真正调用工具（经沙箱）",
    "record": "落库：记录本步观察",
    "reflect": "反思：分析观察决定下一步",
    "finalize": "结算：算 RunResult 落库",
    "supervisor": "主管：决定派给谁、给什么指令",
    "report": "报告：子 Agent 蒸馏轨迹交结构化报告",
    "locator": "定位员：只读探索取证",
    "repairer": "修复员：打补丁跑测试",
    "critic": "审查员：审查 diff 裁决",
}


def _label(node: str) -> str:
    """给节点名附一句中文职责说明（§5.3 展示约定）。

    Args:
        node: 节点名（§5.1/§5.2 节点集合之一）。

    Returns:
        「节点名（职责说明）」格式的展示串；未知节点用破折号占位。
    """
    return f"{node}（{_NODE_LABELS.get(node, '—')}）"


# ── codefix run ───────────────────────────────────────────────────────────────


@app.command()
def run(
    repo: Annotated[str, typer.Option("--repo", help="目标仓库路径")],
    test: Annotated[str, typer.Option("--test", help="失败测试命令")],
    desc: Annotated[str | None, typer.Option("--desc", help="Issue 描述")] = None,
    mode: Annotated[
        str | None, typer.Option("--mode", help="react|plan_execute|multiagent")
    ] = None,
    max_steps: Annotated[int | None, typer.Option("--max-steps", help="步数上限")] = None,
    approve: Annotated[str | None, typer.Option("--approve", help="auto|manual")] = None,
    config: Annotated[str | None, typer.Option("--config", help="settings.yaml 路径")] = None,
    copy: Annotated[
        bool, typer.Option("--copy", help="快照仓库到工作区副本执行（不改动原仓库）")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help="JSON 输出结果")] = False,
) -> None:
    """驱动一次完整修复 Run（三种模式可选）。

    Args:
        repo: 目标仓库路径。
        test: 失败测试命令。
        desc: 可选 Issue 描述。
        mode: 运行模式覆盖（None 用 settings.agent.mode）。
        max_steps: 步数上限覆盖。
        approve: 审批模式覆盖（auto|manual）。
        config: settings.yaml 路径覆盖。
        copy: True 时先把仓库快照到 data/workspaces/<名>-<时间戳>/，
            Agent 只在副本上干活，原始仓库零改动（重复验收天然可复现）。
        json_output: True 时仅输出 JSON 结果（供脚本消费）。

    Returns:
        无（typer 命令）；以退出码表达结局——0 成功 / 1 任务失败 / 2 配置错误。

    Raises:
        typer.Exit: 按退出码协议终止进程。
    """
    try:
        settings = load_settings(config)
    except ConfigError as exc:
        # 配置错误 → 退出码 2（§8.13 协议）
        console.print(f"[red]配置错误: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    # 命令行参数是最高优先级：直接覆盖 Settings 属性（规格 §9 配置优先级）
    if mode:
        settings.agent.mode = mode
    if max_steps is not None:
        settings.agent.max_steps = max_steps
    if approve:
        settings.agent.approval = approve

    from codefix.core.runner import AgentRunner

    repo_path = str(Path(repo).resolve())
    workspace_note = ""
    if copy:
        # 快照隔离：copytree 到工作区目录，Run 指向副本（原仓库零改动）。
        # 这是「重复验收前不需要人肉重置基准」的机制化解法。
        import datetime
        import shutil

        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        workspace = Path("data/workspaces") / f"{Path(repo_path).name}-{stamp}"
        shutil.copytree(
            repo_path,
            workspace,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(
                "__pycache__", ".pytest_cache", ".venv", "node_modules", "*.pyc", ".git"
            ),
        )
        # 快照自建 git 边界（init + 初始 commit）：副本无 .git 时
        # git_diff/git_status 会向上找到主项目仓库输出无关 diff（实测
        # 污染）；自建后 Agent 的 git 工具如实反映副本内改动。
        import subprocess

        subprocess.run(
            ["git", "init", "-q"], cwd=workspace, capture_output=True,
            timeout=30, check=False,
        )
        subprocess.run(
            ["git", "-c", "user.name=codefix-snapshot", "-c", "user.email=snapshot@local",
             "add", "-A"], cwd=workspace, capture_output=True, timeout=30, check=False,
        )
        subprocess.run(
            ["git", "-c", "user.name=codefix-snapshot", "-c", "user.email=snapshot@local",
             "commit", "-q", "-m", "snapshot: 修复前基线", "--allow-empty"],
            cwd=workspace, capture_output=True, timeout=30, check=False,
        )
        repo_path = str(workspace.resolve())
        workspace_note = f"工作区副本: {repo_path}"
        console.print(f"[cyan]已快照仓库 → {repo_path}（原仓库不会被改动）[/cyan]")

    task = Task(repo_path=repo_path, test_command=test, description=desc or "")
    try:
        runner = AgentRunner.create(settings)
    except ConfigError as exc:
        console.print(f"[red]配置错误: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    if json_output:
        result = runner.run(task)
        console.print_json(json.dumps(result.to_dict(), ensure_ascii=False))
    else:
        result = runner.run(task, on_update=_make_display(settings))
        _print_result(result, settings)
    # 副本模式下提示修好的代码在哪（补丁证据已同时存 patches 表）
    if copy and workspace_note and not json_output:
        console.print(f"[cyan]{workspace_note}（修好的代码与 diff 都在这里）[/cyan]")
    # 退出码：成功 0 / 任务失败 1（§8.13）
    raise typer.Exit(code=0 if result.success else 1)


def _make_display(settings: Settings):  # noqa: ANN202 - 闭包签名
    """构造 Runner 的 on_update 回调（rich 实时分步展示）。

    Args:
        settings: 全量配置（当前仅作签名预留）。

    Returns:
        on_update(node, update) 回调函数；渲染 Thought/Action/Observation
        三段式与 multiagent 的 Supervisor 派活行。
    """

    def on_update(node: str, update: dict) -> None:
        """把节点增量渲染到控制台（Thought / Action / Observation 三段式）。

        Args:
            node: 产出增量的节点名。
            update: 该节点的状态增量 dict。

        Returns:
            无（纯 rich 渲染）。
        """
        # multiagent 主管派活行：hops 与目标角色
        if node == "supervisor":
            hops = update.get("hops", "?")
            target = update.get("next_agent", "?")
            instruction = str(update.get("instruction", ""))[:200]
            console.print(
                f"[bold magenta][Supervisor] hops={hops} → 派给 {target}[/bold magenta]"
            )
            if instruction:
                console.print(f"  指令: {instruction}")
            return
        # record 节点增量里带最新工具步：三段式主展示
        steps = update.get("steps") or []
        for step in steps:
            if step.tool:
                console.print(Panel(_label(step.state), style="cyan"))
                if step.thought:
                    console.print(f"[bold]Thought[/bold]: {step.thought}")
                console.print(f"[bold]Action[/bold]: {step.tool}({step.args})")
                ok_style = "green" if step.ok else "red"
                console.print(
                    f"[bold]Observation[/bold] [{ok_style}]{'ok' if step.ok else 'FAILED'}"
                    f"[/{ok_style}]: {step.observation[:1500]}"
                )
            elif step.state in ("diagnose", "plan", "reflect", "finalize", "report"):
                console.print(
                    f"[dim]· {_label(step.state)}: {step.observation[:300]}[/dim]"
                )

    return on_update


def _print_result(result: RunResult, settings: Settings) -> None:
    """打印 Run 结算摘要与补丁 diff。

    Args:
        result: Run 结算（状态/用量/补丁/分角色账单）。
        settings: 全量配置（成本币种符号从 llm.currency 解析）。

    Returns:
        无（纯控制台渲染）。
    """
    style = "green" if result.success else "red"
    console.print(f"[{style}]Run 结束: status={result.status} success={result.success}[/{style}]")
    total_tokens = result.prompt_tokens + result.completion_tokens
    console.print(
        f"  步数 {result.steps} · tokens {total_tokens}"
        f" · 耗时 {result.duration_ms}ms"
        f" · 成本≈{settings.llm.currency_symbol}{result.cost_usd:.4f}（估算值，非账单）"
    )
    if result.final_output:
        console.print(f"  终态: {result.final_output}")
    for patch in result.patches:
        console.print(f"[bold]补丁: {patch.get('file')}[/bold]")
        # 补丁 diff 语法高亮（§8.13 实时输出要求）
        console.print(Syntax(str(patch.get("diff", "")), "diff", theme="ansi_dark"))
    if result.usage_by_agent:
        table = Table(title="分角色用量（multiagent）")
        table.add_column("角色")
        table.add_column("steps")
        table.add_column("tokens")
        for role, usage in sorted(result.usage_by_agent.items()):
            table.add_row(role, str(usage.get("steps", 0)),
                          str(usage.get("total_tokens", 0)))
        console.print(table)


# ── codefix runs list / show / replay ────────────────────────────────────────


@runs_app.command("list")
def runs_list(
    limit: Annotated[int, typer.Option("--limit", help="最多列出条数")] = 50,
) -> None:
    """列出历史 Run（状态/步数/耗时/成本/模式）。

    Args:
        limit: 最多列出条数。

    Returns:
        无（渲染 rich 表格后正常退出）。
    """
    settings = load_settings(None)
    store = RunStore(settings.db_path())
    rows = store.list_runs(limit)
    table = Table(title=f"Runs（最近 {len(rows)} 条）")
    for col in ("run_id", "mode", "status", "success", "steps", "duration_ms", "cost_usd", "repo"):
        table.add_column(col)
    for row in rows:
        table.add_row(*(str(row.get(col, "")) for col in table.columns))
        # ↑ 逐列取值：list_runs 返回的 dict 字段与列名一致
    console.print(table)
    store.close()


@runs_app.command("show")
def runs_show(run_id: Annotated[str, typer.Argument(help="Run id")]) -> None:
    """展示一次 Run 的详情与完整轨迹。

    Args:
        run_id: Run 唯一 id（runs list 的第一列）。

    Returns:
        无（渲染详情面板/轨迹表/补丁 diff）；Run 不存在时退出码 1。

    Raises:
        typer.Exit: Run 不存在。
    """
    settings = load_settings(None)
    store = RunStore(settings.db_path())
    try:
        info = store.get_run(run_id)
    except KeyError:
        console.print(f"[red]Run 不存在: {run_id}[/red]")
        raise typer.Exit(code=1) from None
    console.print(Panel(json.dumps(info, ensure_ascii=False, indent=2), title=f"Run {run_id}"))
    table = Table(title="轨迹")
    for col in ("idx", "state", "agent", "tool", "ok", "observation"):
        table.add_column(col)
    for step in store.get_steps(run_id):
        table.add_row(
            str(step["idx"]),
            _label(str(step["state"])),
            str(step.get("agent", "")),
            str(step.get("tool", "")),
            "✓" if step.get("ok") else "✗",
            str(step.get("observation", ""))[:120],
        )
    console.print(table)
    patches = store.get_patches(run_id)
    for patch in patches:
        console.print(f"[bold]补丁: {patch.get('file')}[/bold]")
        console.print(Syntax(str(patch.get("diff", "")), "diff", theme="ansi_dark"))
    store.close()


@runs_app.command("replay")
def runs_replay(run_id: Annotated[str, typer.Argument(help="Run id")]) -> None:
    """从事件流重建完整 Step 序列；事件缺失时降级读 steps 表（§13.2）。

    Args:
        run_id: Run 唯一 id。

    Returns:
        无（渲染回放表并标注回放源：事件流或降级 steps 表）。
    """
    settings = load_settings(None)
    trace = TraceStore(settings.traces_dir())
    steps = trace.replay(run_id)
    source = "events.jsonl（事件流）"
    if not steps:
        # 降级路径：事件文件缺失 → 读 steps 表（不是错误，是 §13.2 的设计）
        store = RunStore(settings.db_path())
        rows = store.get_steps(run_id)
        steps = [row for row in rows]
        source = "steps 表（降级）"
        store.close()
    console.print(f"[dim]回放源: {source}[/dim]")
    table = Table(title=f"Replay {run_id}")
    for col in ("idx", "state", "agent", "tool", "ok", "observation"):
        table.add_column(col)
    for step in steps:
        # 事件流回放给 Step 对象；降级路径给 dict——两种都按字段取值
        get = step.__dict__.get if hasattr(step, "__dict__") else step.get
        table.add_row(
            str(get("idx", "")),
            _label(str(get("state", ""))),
            str(get("agent", "")),
            str(get("tool", "")),
            "✓" if get("ok", True) else "✗",
            str(get("observation", ""))[:120],
        )
    console.print(table)


# ── codefix eval ──────────────────────────────────────────────────────────────


@app.command(name="eval")
def eval_cmd(
    bench: Annotated[str, typer.Option("--bench", help="tasks.jsonl 路径")],
    mode: Annotated[str | None, typer.Option("--mode", help="限定单模式")] = None,
    baseline: Annotated[str | None, typer.Option("--baseline", help="single_shot")] = None,
    report: Annotated[
        str | None,
        typer.Option("--report", help="报告文件名前缀（不传则自动带时间戳，永不覆盖旧报告）"),
    ] = None,
    keep_workspaces: Annotated[
        str | None,
        typer.Option("--keep-workspaces", help="保留快照副本的目录（默认临时目录自动清理）"),
    ] = None,
) -> None:
    """跑基准评估，产出 report.json / report.md（含四模式对比）。

    Args:
        bench: tasks.jsonl 路径（§11.1 格式）。
        mode: 限定单一模式（None = 三种 Agent 模式全跑）。
        baseline: "single_shot" 时加跑无循环基线。
        report: 报告输出文件名前缀（默认 report）。
        keep_workspaces: 保留每个任务 × 模式的仓库快照副本到该目录，
            供事后核对修复后的代码（默认用临时目录、跑完自动清理）。

    Returns:
        无（写出 {prefix}.json 与 {prefix}.md 后正常退出）。

    Raises:
        typer.Exit: eval 包不可导入时退出码 2。
    """
    # eval/ 是仓库根目录的独立包：加入 sys.path 后延迟导入
    root = str(Path.cwd())
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from eval.harness import EvalHarness
    except ImportError as exc:
        console.print(f"[red]eval 包不可导入: {exc}（请在项目根目录运行）[/red]")
        raise typer.Exit(code=2) from exc
    settings = load_settings(None)
    harness = EvalHarness(settings, keep_workspace_dir=keep_workspaces)
    result = harness.run(bench, mode=mode, baseline=baseline)
    # 前缀策略：用户显式指定 → 按指定名输出（覆盖同名旧报告是明确选择）；
    # 未指定 → 自动带时间戳前缀，每轮评估天然留存、绝不静默覆盖历史报告
    # （看板 Evaluation 页按修改时间取最新，历史报告可随时切换查看）。
    import datetime

    prefix = report or f"report-{datetime.datetime.now():%Y%m%d-%H%M%S}"
    json_path = Path(f"{prefix}.json")
    md_path = Path(f"{prefix}.md")
    json_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # 报告货币符号跟配置走（默认 CNY → ¥）；成本口径见 settings.llm 注释
    md_path.write_text(
        result.to_markdown(currency_symbol=settings.llm.currency_symbol),
        encoding="utf-8",
    )
    console.print(f"报告已写入: [bold]{json_path}[/bold] / [bold]{md_path}[/bold]")


# ── codefix mcp list ──────────────────────────────────────────────────────────


@app.command("mcp")
def mcp_list() -> None:
    """列出 MCP 服务器配置（client 侧，规格 §8.2）。

    Args:
        无（配置从 settings.mcp 读）。

    Returns:
        无（渲染服务器表；未启用/未配置时打印提示）。
    """
    settings = load_settings(None)
    if not settings.mcp.enabled:
        console.print("MCP 未启用（settings.mcp.enabled=false）")
        return
    if not settings.mcp.servers:
        console.print("MCP 已启用但未配置任何服务器")
        return
    table = Table(title="MCP Servers")
    table.add_column("server")
    table.add_column("transport")
    for name, conf in settings.mcp.servers.items():
        table.add_row(name, str((conf or {}).get("transport", "?")))
    console.print(table)


if __name__ == "__main__":
    app()
