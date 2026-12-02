"""Unit：评估跑批的快照工作区隔离（原始基准仓库零改动）。"""

from pathlib import Path

import pytest

from codefix.core.settings import Settings
from eval.harness import EvalHarness


@pytest.fixture()
def harness(settings: Settings, tmp_path: Path) -> EvalHarness:
    """绑定临时工作区根目录的评估器（不跑任何 Run）。"""
    h = EvalHarness(settings)
    h._workspace_root = tmp_path / "work"
    h._workspace_root.mkdir()
    return h


def _task_info(repo: Path) -> dict:
    """最小任务行（repo_abs 已解析形状）。"""
    return {
        "task_id": "t001",
        "repo_abs": str(repo),
        "test_command": "python -m pytest -q .",
        "expected_files": ["calc.py"],
    }


def test_load_benchmark_resolves_project_root_relative_paths(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """主 tasks.jsonl 的「项目根相对」repo 路径正确解析（不再拼重前缀）。"""
    from tests.conftest import PROJECT_ROOT

    # pytest 从项目根运行：cwd 即项目根，模拟真实 CLI 场景
    monkeypatch.chdir(PROJECT_ROOT)
    h = EvalHarness(settings)
    tasks = h._load_benchmark(str(PROJECT_ROOT / "eval/benchmarks/tasks.jsonl"))

    assert len(tasks) == 30
    # 逐条断言：解析出的绝对路径必须真实存在（此前 bug 会拼成
    # eval/benchmarks/eval/benchmarks/repos/... 双重前缀）
    for info in tasks:
        repo = Path(info["repo_abs"])
        assert repo.is_dir(), f"{info['task_id']} 的仓库路径不存在: {repo}"
        assert repo.name.startswith("repo_")
    # 且没有「双前缀」路径形状
    assert not any(
        "eval\\benchmarks\\eval" in info["repo_abs"] or "eval/benchmarks/eval" in info["repo_abs"]
        for info in tasks
    )


def test_load_benchmark_prefers_bench_relative_for_subset(
    settings: Settings, tmp_path: Path
) -> None:
    """「基准文件目录相对」约定（样例子集）依然兼容。"""
    import json as _json

    repo = tmp_path / "repos" / "repo_x"
    repo.mkdir(parents=True)
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    bench = tmp_path / "bench.jsonl"
    bench.write_text(
        _json.dumps({"task_id": "x", "repo": "repos/repo_x", "test_command": "pytest"}) + "\n",
        encoding="utf-8",
    )
    h = EvalHarness(settings)
    tasks = h._load_benchmark(str(bench))
    assert tasks[0]["repo_abs"] == str(repo.resolve())


def test_run_default_workspace_under_project_dir(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """默认快照根目录在项目 data/workspaces/eval-<时间戳> 下且跑完自动清理。

    实测动机：%TEMP%（C 盘）路径曾出现在 runs 表造成误导，且大仓库快照
    挤压系统盘——默认位置改为项目目录（README 已同步说明）。
    """
    monkeypatch.chdir(tmp_path)  # data/workspaces 相对 cwd（CLI 场景为项目根）
    h = EvalHarness(settings)
    # 打桩跑批：不真实执行任务，只验证根目录的创建与清理生命周期
    h._load_benchmark = lambda p: [
        {"task_id": "t001", "repo_abs": str(tmp_path), "test_command": "pytest",
         "expected_files": ["calc.py"]}
    ]
    h._run_one = lambda info, mode: {
        "task_id": info["task_id"], "mode": mode, "run_id": "run-x",
        "success": True, "status": "DONE", "steps": 1, "tokens": 10,
        "cost_usd": 0.0, "duration_ms": 1, "patches": [],
        "tool_total": 1, "tool_valid": 1, "had_approval": False,
        "task_info": info, "workspace": "stub",
    }
    report = h.run("dummy.jsonl", mode="react")
    assert report.total == 1
    # 根目录落在项目 data/workspaces/ 下，且跑批结束已清空 eval-* 副本
    ws_root = tmp_path / "data" / "workspaces"
    assert ws_root.is_dir()
    assert not list(ws_root.glob("eval-*")), "默认快照根目录应在跑完后自动清理"


def test_harness_verbose_progress_output(settings: Settings, tmp_path: Path, capsys) -> None:  # noqa: ANN001
    """verbose=True 逐任务打印进度行；False 完全静音（长跑批可观测性）。"""
    from codefix.core.types import ChatResponse, ToolCall
    from tests.conftest import PROJECT_ROOT
    from tests.fixtures.llm import FakeLLM

    conf = Settings()
    conf.store.db_path = str(tmp_path / "runs.db")
    conf.store.traces_dir = str(tmp_path / "traces")
    conf.config_dir = str(PROJECT_ROOT / "config")
    conf.graph.checkpointer = "memory"
    conf.agent.approval = "auto"

    class _FinishLLM(FakeLLM):
        """直答 LLM：decide 直接 finish（任务快速收尾，供进度行测试）。"""

        def chat(self, messages, tools=None, **kwargs):  # noqa: ANN001, ANN202
            if tools is not None:
                call = ToolCall(id="c1", name="finish", arguments={"summary": "done"})
                return ChatResponse(
                    content="结束", tool_calls=[call], model="fin",
                    usage={"prompt_tokens": 10, "completion_tokens": 5},
                )
            return ChatResponse(content="{}")

    repo = tmp_path / "vrepo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8"
    )
    info = {"task_id": "tv", "repo_abs": str(repo),
            "test_command": "python -m pytest -q .", "expected_files": ["calc.py"]}

    # verbose=True：跑完应能看到 [eval] 进度行
    h = EvalHarness(conf, llm=_FinishLLM(), verbose=True)
    h._workspace_root = tmp_path / "ws1"
    h._workspace_root.mkdir()
    h._run_one(info, "react")
    out = capsys.readouterr().out
    assert "[eval]" in out and "tv" in out and "react" in out

    # verbose=False：同样的任务零输出
    h2 = EvalHarness(conf, llm=_FinishLLM(), verbose=False)
    h2._workspace_root = tmp_path / "ws2"
    h2._workspace_root.mkdir()
    h2._run_one(info, "react")
    out2 = capsys.readouterr().out
    assert out2 == ""


def test_snapshot_git_boundary(harness: EvalHarness, toy_repo: Path) -> None:
    """快照副本自建 git 边界：git_diff 不再读到主项目仓库（实测污染修复）。

    快照搬进项目目录后，副本无 .git 时 git 命令会向上找到主项目仓库，
    Agent 的 git_diff 输出的是项目源码的无关 diff——自建 init+commit 后
    边界落在副本自身，critic 的审查工具也从此可用。
    """
    import subprocess

    info = _task_info(toy_repo)
    workspace = harness._snapshot_repo(info, "react")
    copy = Path(workspace)
    # 副本内自有 .git 边界，且初始 commit 完成（git diff 输出为空而非主项目 diff）
    assert (copy / ".git").exists()
    proc = subprocess.run(
        ["git", "diff", "HEAD"], cwd=copy, capture_output=True, text=True, timeout=30
    )
    assert proc.returncode == 0
    assert "codefix" not in proc.stdout  # 不得泄漏主项目源码的 diff
    # 副本内改动可被 git_diff 如实反映（critic 审查链路打通）
    (copy / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    proc2 = subprocess.run(
        ["git", "diff"], cwd=copy, capture_output=True, text=True, timeout=30
    )
    assert "a + b" in proc2.stdout


def test_snapshot_creates_independent_copy(harness: EvalHarness, toy_repo: Path) -> None:
    """快照副本独立存在：写副本不动源仓（隔离机制核心断言）。"""
    info = _task_info(toy_repo)
    workspace = harness._snapshot_repo(info, "react")

    copy = Path(workspace)
    assert (copy / "calc.py").exists()
    # 在副本上「修复」——源仓库必须保持 buggy
    (copy / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    assert "return a - b" in (toy_repo / "calc.py").read_text(encoding="utf-8")
    assert "return a + b" in (copy / "calc.py").read_text(encoding="utf-8")


def test_snapshot_per_mode_independent(harness: EvalHarness, toy_repo: Path) -> None:
    """同一任务的各模式各拿一份快照：模式间互不串扰。"""
    info = _task_info(toy_repo)
    react_ws = Path(harness._snapshot_repo(info, "react"))
    multi_ws = Path(harness._snapshot_repo(info, "multiagent"))
    assert react_ws != multi_ws
    # 各自独立可写
    (react_ws / "calc.py").write_text("fixed-react", encoding="utf-8")
    assert (multi_ws / "calc.py").read_text(encoding="utf-8") != "fixed-react"


def test_snapshot_skips_noise_dirs(harness: EvalHarness, toy_repo: Path) -> None:
    """快照跳过噪声目录（__pycache__/.pytest_cache 等）。"""
    noise = toy_repo / "__pycache__"
    noise.mkdir()
    (noise / "x.pyc").write_text("binary", encoding="utf-8")
    workspace = harness._snapshot_repo(_task_info(toy_repo), "react")
    assert not (Path(workspace) / "__pycache__").exists()


def test_snapshot_missing_repo_raises(harness: EvalHarness, tmp_path: Path) -> None:
    """源仓库不存在：立即报错（基准损坏不静默空跑）。"""
    info = _task_info(tmp_path / "nope")
    with pytest.raises(FileNotFoundError):
        harness._snapshot_repo(info, "react")


def test_run_one_uses_workspace_not_source(settings: Settings, tmp_path: Path) -> None:
    """_run_one 全链路：Run 只动副本，源仓库全程保持 buggy。"""
    conf = Settings()
    conf.store.db_path = str(tmp_path / "runs.db")
    conf.store.traces_dir = str(tmp_path / "traces")
    from tests.conftest import PROJECT_ROOT

    conf.config_dir = str(PROJECT_ROOT / "config")
    conf.graph.checkpointer = "memory"
    conf.agent.approval = "auto"

    # 独立小仓库（复用 conftest 模板手造，避免 fixture 路径依赖）
    from tests.conftest import make_fixed_diff

    repo = tmp_path / "src_repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    from tests.fixtures.llm import FakeLLM

    llm = FakeLLM(
        tool_script=[
            {"name": "apply_patch",
             "arguments": {"path": "calc.py", "diff": make_fixed_diff()}},
            {"name": "run_tests", "arguments": {}},
        ],
        json_script=[
            '{"analysis": "ok", "next_action": "继续", "should_replan": false}',
        ],
    )
    h = EvalHarness(conf, llm=llm)
    h._workspace_root = tmp_path / "ws"
    h._workspace_root.mkdir()

    record = h._run_one(_task_info(repo), "react")

    # 测试真通过了（在副本上）；源仓库仍然 buggy——这就是隔离验收点
    assert record["success"] is True
    assert record["workspace"] != str(repo)
    assert "return a - b" in (repo / "calc.py").read_text(encoding="utf-8")
    fixed = (Path(record["workspace"]) / "calc.py").read_text(encoding="utf-8")
    assert "return a + b" in fixed
