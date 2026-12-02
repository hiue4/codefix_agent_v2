"""EvalHarness：基准驱动的评估执行器（规格 §8.12 / §11）。

架构位置：本模块位于 eval/ 包，上游是 CLI 的 codefix eval 与测试；下游调用
codefix.core.runner.AgentRunner（三种 Agent 模式）、codefix.llm（single_shot
基线）与 codefix.store（失败分类时读 steps 表）。

依赖边界：允许依赖 codefix 包公开接口与标准库；禁止 import codefix 内部
私有模块路径（只走 AgentRunner / RunStore / LLMFactory 门面）。

关键概念：
    - 「测试即奖励」：每个任务的唯一裁判是 RunResult.success（内部就是
      run_tests 的退出码），LLM 自称完成不算数。
    - 「四模式同台」：single_shot（无循环直答基线）/ react / plan_execute /
      multiagent 在同一批任务上各跑一遍，报告产出对比表（AC18）。
    - 「评估强制 auto 审批」：基准跑批不能停在人工审批上——harness 就地
      把 settings.agent.approval 覆盖为 auto（规格 §11.4 之隐含前提）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from eval.metrics import EvalReport, classify_failure

if TYPE_CHECKING:
    from codefix.core.settings import Settings
    from codefix.core.types import RunResult

_AGENT_MODES = ("react", "plan_execute", "multiagent")


class EvalHarness:
    """基准评估执行器。

    关键属性：
        settings: 全量配置（评估期间 approval 被覆盖为 auto）。
        _runs: 逐任务原始记录（聚合与失败分类的数据源）。

    生命周期：一次评估一个实例；不可跨评估复用（内部累积状态）。
    """

    def __init__(
        self, settings: Settings, llm: Any | None = None, keep_workspace_dir: str | None = None,
        verbose: bool = True,
    ) -> None:
        """初始化评估器。

        Args:
            settings: 全量配置；评估期间会被就地覆盖 approval=auto。
            llm: LLM 客户端覆盖（None = LLMFactory 按配置创建；测试传 FakeLLM）。
            keep_workspace_dir: 工作区保留目录（None = 临时目录自动清理）。
                每个任务 × 模式都会把基准仓库快照到该目录下的独立副本，
                Agent 只在副本上干活——原始基准仓库永远保持 buggy 状态。
            verbose: True 时逐任务打印进度行（CLI 长跑批的可观测性前提；
                测试与脚本消费方传 False 静音）。

        Returns:
            无（构造器）。
        """
        self.settings = settings
        self.llm = llm
        self.keep_workspace_dir = keep_workspace_dir
        self.verbose = verbose
        # 评估跑批不允许卡在人工审批：统一 auto（测试即奖励的隐含前提）
        self.settings.agent.approval = "auto"
        self._runs: list[dict[str, Any]] = []
        self._workspace_root: Path | None = None

    # ── 主入口 ───────────────────────────────────────────────────────────────

    def run(
        self,
        benchmark_path: str,
        *,
        mode: str | None = None,
        baseline: str | None = None,
    ) -> EvalReport:
        """跑基准并聚合报告（规格 §8.12 签名）。

        Args:
            benchmark_path: tasks.jsonl 路径（§11.1 格式，每行一个 Task）。
            mode: 限定单一 Agent 模式（None = 三种模式全跑）。
            baseline: "single_shot" 时加跑无循环基线并进对比表。

        Returns:
            EvalReport；modes 块含每个模式的分指标，baseline 块含基线指标。
        """
        tasks = self._load_benchmark(benchmark_path)
        modes = [mode] if mode else list(_AGENT_MODES)
        self._runs = []

        # 工作区根目录：每个任务 × 模式一个仓库快照副本（隔离写入，原始
        # 基准仓库零改动）。默认放**项目目录下** data/workspaces/eval-<时间戳>/
        # ——不再用系统 %TEMP%（实测教训：C 盘路径出现在 runs 表里造成误导，
        # 且大仓库快照会挤压系统盘）；keep_workspace_dir 指定时改用该目录
        # 并保留副本供事后核对，默认跑完自动清理。
        import datetime
        import shutil

        cleanup_path: Any = None
        if self.keep_workspace_dir:
            self._workspace_root = Path(self.keep_workspace_dir)
            self._workspace_root.mkdir(parents=True, exist_ok=True)
        else:
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            self._workspace_root = Path("data/workspaces") / f"eval-{stamp}"
            self._workspace_root.mkdir(parents=True, exist_ok=True)
            cleanup_path = self._workspace_root

        # 逐模式逐任务：同一任务在每种模式下都拿到全新 buggy 快照
        try:
            for mode_name in modes:
                for task_info in tasks:
                    record = self._run_one(task_info, mode_name)
                    self._runs.append(record)
            if baseline == "single_shot":
                for task_info in tasks:
                    record = self._run_single_shot(task_info)
                    self._runs.append(record)
        finally:
            # finally 清理：评估异常中断也不在项目目录留垃圾；删除失败
            # （Windows 文件占用等）静默忽略——清理失败不应吞掉评估结果
            if cleanup_path is not None:
                shutil.rmtree(cleanup_path, ignore_errors=True)
            self._workspace_root = None

        return self._aggregate(modes, baseline)

    # ── 任务装载与仓库重置 ───────────────────────────────────────────────────

    def _load_benchmark(self, path: str) -> list[dict[str, Any]]:
        """装载 tasks.jsonl（每行一个 Task JSON，§11.1）。

        Args:
            path: jsonl 文件路径。

        Returns:
            任务 dict 列表；repo 相对路径按基准文件所在目录解析为绝对路径。

        Raises:
            FileNotFoundError: 基准文件不存在——评估不可静默空跑。
        """
        bench_path = Path(path)
        if not bench_path.exists():
            raise FileNotFoundError(f"基准文件不存在: {bench_path}")
        tasks: list[dict[str, Any]] = []
        for line in bench_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            task_info = json.loads(line)
            # repo 相对路径双候选解析：主 tasks.jsonl 用「项目根相对」约定
            # （§11.1 样例原文 eval/benchmarks/repos/...），样例子集等自制
            # 基准用「基准文件目录相对」约定——先命中谁用谁，都不存在时
            # 报基准文件目录下的候选路径（快照层会给出可读错误）。
            repo = Path(task_info["repo"])
            if repo.is_absolute():
                task_info["repo_abs"] = str(repo)
            else:
                candidates = [
                    (bench_path.parent / repo).resolve(),
                    (Path.cwd() / repo).resolve(),
                ]
                task_info["repo_abs"] = next(
                    (str(c) for c in candidates if c.exists()), str(candidates[0])
                )
            tasks.append(task_info)
        return tasks

    def _snapshot_repo(self, task_info: dict[str, Any], mode: str) -> str:
        """把基准仓库快照到独立工作区副本，返回副本路径。

        Args:
            task_info: 任务行（repo_abs 指向原始 buggy 仓库）。
            mode: 当前模式名（用于副本命名，同一任务各模式互不串扰）。

        Returns:
            副本目录绝对路径（{workspace_root}/{task_id}_{mode}）。Agent 与
            测试全部在副本上执行——原始仓库零改动，重复跑批天然可复现。

        Raises:
            FileNotFoundError: 原始仓库不存在（基准损坏应立即暴露）。

        Side Effects:
            复制目录树（跳过 __pycache__/.pytest_cache/.git 等噪声）。
        """
        import shutil

        source = Path(task_info["repo_abs"])
        if not source.is_dir():
            raise FileNotFoundError(f"基准仓库不存在: {source}")
        assert self._workspace_root is not None  # run() 负责创建；防御性断言
        dest = self._workspace_root / f"{task_info.get('task_id', 'task')}_{mode}"
        # shutil.copytree 的 ignore 钩子：噪声目录不进副本（保持基准最小形态）
        shutil.copytree(
            source,
            dest,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".git", "*.pyc"),
        )
        # 快照副本自建 git 边界：init + 初始 commit。实测教训（快照搬进
        # 项目目录后）：副本无 .git 时 git_diff 会向上找到主项目仓库，
        # Agent 看到的是项目源码的无关 diff（纯噪音）；自建边界后
        # critic 的 git_diff/git_status 也能如实展示「repairer 改了什么」。
        import subprocess

        subprocess.run(
            ["git", "init", "-q"], cwd=dest, capture_output=True, timeout=30, check=False
        )
        subprocess.run(
            ["git", "-c", "user.name=codefix-snapshot", "-c", "user.email=snapshot@local",
             "add", "-A"], cwd=dest, capture_output=True, timeout=30, check=False,
        )
        subprocess.run(
            ["git", "-c", "user.name=codefix-snapshot", "-c", "user.email=snapshot@local",
             "commit", "-q", "-m", "snapshot: buggy 基线", "--allow-empty"],
            cwd=dest, capture_output=True, timeout=30, check=False,
        )
        return str(dest)

    # ── 单任务执行 ───────────────────────────────────────────────────────────

    def _run_one(self, task_info: dict[str, Any], mode: str) -> dict[str, Any]:
        """以指定 Agent 模式跑一个任务并采集指标原料。

        Args:
            task_info: 任务行（repo_abs 已解析）。
            mode: react | plan_execute | multiagent。

        Returns:
            记录 dict：task_id/mode/run_id/success/steps/tokens/cost/duration
            /patches/tool 步统计/审批标记/workspace（快照副本路径）。
        """
        from codefix.core.runner import AgentRunner
        from codefix.core.types import Task

        # 快照隔离：Run 在副本上执行，原始基准仓库保持 buggy（可复现性关键）
        workspace = self._snapshot_repo(task_info, mode)
        # 每任务覆盖模式设置：AgentRunner.create 读 settings.agent.mode
        self.settings.agent.mode = mode
        runner = AgentRunner.create(self.settings, llm=self.llm)
        task = Task(
            repo_path=workspace,
            test_command=task_info["test_command"],
            description=task_info.get("description", ""),
            task_id=task_info.get("task_id", ""),
        )
        started = time.time()
        result = runner.run(task)
        record = self._record_of(result, task_info, mode, started)
        record["workspace"] = workspace
        if self.verbose:
            # 进度行：长跑批（30 任务 × N 模式）终端不静默的最低保障
            print(
                f"[eval] {mode} {task_info.get('task_id', '?')} → "
                f"{'通过' if record['success'] else '失败'}"
                f"（{record['steps']}步 {record['tokens']}tok {record['duration_ms']}ms "
                f"run={result.run_id}）",
                flush=True,
            )
        return record

    def _run_single_shot(self, task_info: dict[str, Any]) -> dict[str, Any]:
        """single_shot 基线：无 Agent 循环，任务直接丢给 LLM 一次。

        Args:
            task_info: 任务行。

        Returns:
            与 _run_one 同构的记录（mode="single_shot"）。

        Side Effects:
            把 LLM 直答的修复写进**快照副本**并跑一次测试（原始仓库零改动）。
        """
        from codefix.llm.llm_factory import LLMFactory

        workspace = self._snapshot_repo(task_info, "single_shot")
        started = time.time()
        repo = Path(workspace)
        # 基线给 LLM 的上下文：仓库全部 .py 文件原文（小仓库，直给不检索）
        files_text = []
        for py in sorted(repo.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            files_text.append(f"# 文件: {py.relative_to(repo)}\n{py.read_text(encoding='utf-8')}")
        prompt = (
            "你是代码修复助手。以下仓库的测试失败，请直接给出修复后的完整文件内容。\n\n"
            f"# 测试命令\n{task_info['test_command']}\n\n# 仓库文件\n" + "\n\n".join(files_text)
            + '\n\n# 输出格式（严格 JSON）\n'
            '{"patches": [{"file": "相对路径", "content": "修复后全文"}]}'
        )
        success = False
        prompt_tokens = completion_tokens = 0
        patches: list[dict[str, Any]] = []
        try:
            # llm 覆盖：测试注入 FakeLLM；None 时按配置走 LLMFactory
            llm = self.llm if self.llm is not None else LLMFactory.create(self.settings)
            from codefix.core.parsing import call_json
            from codefix.core.types import Message

            parsed, response = call_json(llm, [Message(role="user", content=prompt)])
            if response is not None:
                prompt_tokens = response.prompt_tokens
                completion_tokens = response.completion_tokens
            if parsed:
                for patch in parsed.get("patches", []):
                    target = (repo / str(patch.get("file", ""))).resolve()
                    # 路径边界：基线也不允许写仓库外（与 Guard 同款约束）
                    if target.is_relative_to(repo.resolve()) and patch.get("content") is not None:
                        target.write_text(str(patch["content"]), encoding="utf-8")
                        patches.append({"file": str(patch.get("file")), "diff": ""})
            # 基线同样以测试为唯一裁判
            import subprocess

            proc = subprocess.run(
                task_info["test_command"],
                shell=True,
                cwd=repo,
                capture_output=True,
                timeout=180,
            )
            success = proc.returncode == 0
        except Exception:  # noqa: BLE001 - 基线失败即记 0 分，不让单任务炸评估
            success = False
        if self.verbose:
            print(
                f"[eval] single_shot {task_info.get('task_id', '?')} → "
                f"{'通过' if success else '失败'}"
                f"（{int((time.time() - started) * 1000)}ms）",
                flush=True,
            )
        return {
            "task_id": task_info.get("task_id", ""),
            "mode": "single_shot",
            "run_id": "",
            "success": success,
            "status": "DONE" if success else "FAILED",
            "steps": 1,
            "tokens": prompt_tokens + completion_tokens,
            "cost_usd": 0.0,
            "duration_ms": int((time.time() - started) * 1000),
            "patches": patches,
            "tool_total": 0,
            "tool_valid": 0,
            "had_approval": False,
            "task_info": task_info,
        }

    def _record_of(
        self, result: RunResult, task_info: dict[str, Any], mode: str, started: float
    ) -> dict[str, Any]:
        """把 RunResult 转成聚合记录（补齐工具步与审批统计）。

        Args:
            result: AgentRunner 产出的结算。
            task_info: 任务行。
            mode: 模式名。
            started: 任务开始时间戳。

        Returns:
            聚合记录 dict（含 steps 表快照供失败分类）。
        """
        from codefix.store import RunStore

        store = RunStore(self.settings.db_path())
        try:
            steps_rows = store.get_steps(result.run_id)
        except KeyError:
            steps_rows = []
        finally:
            store.close()
        # 工具调用合法率口径：全部工具步中 ok（Guard 放行且执行无异常）的比例
        tool_rows = [row for row in steps_rows if row.get("tool")]
        tool_valid = sum(1 for row in tool_rows if row.get("ok", True))
        had_approval = any(
            row.get("state") == "approval" or row.get("tool") in ("write_file", "apply_patch")
            for row in steps_rows
        )
        return {
            "task_id": task_info.get("task_id", ""),
            "mode": mode,
            "run_id": result.run_id,
            "success": result.success,
            "status": result.status,
            "steps": result.steps,
            "tokens": result.prompt_tokens + result.completion_tokens,
            "cost_usd": result.cost_usd,
            "duration_ms": result.duration_ms or int((time.time() - started) * 1000),
            "patches": result.patches,
            "tool_total": len(tool_rows),
            "tool_valid": tool_valid,
            "had_approval": had_approval,
            "task_info": task_info,
            "steps_rows": steps_rows,
        }

    # ── 聚合 ─────────────────────────────────────────────────────────────────

    def _aggregate(self, modes: list[str], baseline: str | None) -> EvalReport:
        """把逐任务记录聚合为 EvalReport（含四模式对比块）。

        Args:
            modes: 跑过的 Agent 模式列表。
            baseline: 基线名（None 或 "single_shot"）。

        Returns:
            填充完毕的 EvalReport；顶层口径聚合全部 Agent 模式运行，
            modes 块按模式分列，baseline 块为 single_shot 指标。
        """
        agent_runs = [r for r in self._runs if r["mode"] in _AGENT_MODES]

        def _block(records: list[dict[str, Any]]) -> dict[str, Any]:
            """聚合一组记录为指标块（pass@1 / 平均量）。

            Args:
                records: 同一模式（或基线）的逐任务记录列表。

            Returns:
                指标 dict：total/passed/pass_at_1/avg_steps/avg_tokens/
                avg_cost_usd/avg_duration_ms；空列表时全 0（除零防御）。
            """
            total = len(records)
            passed = sum(1 for r in records if r["success"])
            # 各平均量：无记录时置 0（除零防御）
            if total == 0:
                return {
                    "total": 0, "passed": 0, "pass_at_1": 0.0, "avg_steps": 0.0,
                    "avg_tokens": 0.0, "avg_cost_usd": 0.0, "avg_duration_ms": 0.0,
                }
            return {
                "total": total,
                "passed": passed,
                "pass_at_1": passed / total,
                "avg_steps": sum(r["steps"] for r in records) / total,
                "avg_tokens": sum(r["tokens"] for r in records) / total,
                "avg_cost_usd": sum(r["cost_usd"] for r in records) / total,
                "avg_duration_ms": sum(r["duration_ms"] for r in records) / total,
            }

        report = EvalReport(mode=" ".join(modes))
        top = _block(agent_runs)
        report.total = top["total"]
        report.passed = top["passed"]
        report.pass_at_1 = top["pass_at_1"]
        report.avg_steps = top["avg_steps"]
        report.avg_tokens = top["avg_tokens"]
        report.avg_cost_usd = top["avg_cost_usd"]
        report.avg_duration_ms = top["avg_duration_ms"]

        # 工具合法率与审批率：跨全部 Agent 运行汇总
        tool_total = sum(r["tool_total"] for r in agent_runs)
        report.tool_call_valid_rate = (
            sum(r["tool_valid"] for r in agent_runs) / tool_total if tool_total else 0.0
        )
        report.approval_rate = (
            sum(1 for r in agent_runs if r["had_approval"]) / len(agent_runs)
            if agent_runs else 0.0
        )

        # 分模式指标块（四模式对比表的数据源）
        for mode_name in modes:
            report.modes[mode_name] = _block(
                [r for r in agent_runs if r["mode"] == mode_name]
            )
        if baseline == "single_shot":
            report.baseline = _block(
                [r for r in self._runs if r["mode"] == "single_shot"]
            )

        # 失败分类：仅 Agent 模式的失败任务（基线失败不分类，避免噪音）
        for record in agent_runs:
            if record["success"]:
                continue
            report.failures.append(
                {
                    "task_id": record["task_id"],
                    "mode": record["mode"],
                    "run_id": record["run_id"],
                    "category": classify_failure(
                        _as_result(record), record["task_info"], record.get("steps_rows", [])
                    ),
                }
            )
        return report


def _as_result(record: dict[str, Any]) -> Any:
    """把记录 dict 包装成 classify_failure 可消费的结果对象。

    Args:
        record: 聚合记录。

    Returns:
        轻量命名空间（status/success/patches/steps 四属性足够分类使用）。
    """
    from types import SimpleNamespace

    return SimpleNamespace(
        status=record["status"],
        success=record["success"],
        patches=record["patches"],
        steps=record["steps"],
    )
