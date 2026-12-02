"""pytest 共享夹具：临时配置、玩具仓库、Runner 工厂（规格 §15）。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from codefix.core.settings import Settings
from codefix.core.types import Task

# 项目根目录（tests/ 的上一级）：提示词目录 config/prompts 按它解析
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 玩具仓库模板：buggy 与 correct 仅差一个运算符（§11.3 样例 t001 同款）
_BUGGY_CALC = "def add(a, b):\n    return a - b\n"
_CORRECT_CALC = "def add(a, b):\n    return a + b\n"
_TEST_CALC = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    """构造指向临时目录的 Settings（测试互不串库）。

    Returns:
        默认配置 + store 路径/tmp 提示词目录指向项目 config/ +
        checkpointer=memory（快且无需清理）+ approval=auto（测试不卡审批）。
    """
    conf = Settings()
    conf.store.db_path = str(tmp_path / "runs.db")
    conf.store.traces_dir = str(tmp_path / "traces")
    # 提示词用项目自带的 config/prompts（真实提示词，非内置兜底）
    conf.config_dir = str(PROJECT_ROOT / "config")
    conf.graph.checkpointer = "memory"
    conf.agent.approval = "auto"
    conf.agent.timeout_seconds = 60
    return conf


@pytest.fixture()
def toy_repo(tmp_path: Path) -> Path:
    """构造玩具仓库：calc.py 带 bug + 正确的 test_calc.py（跑 pytest 必失败）。

    Returns:
        仓库根目录 Path；测试用后随 tmp_path 自动清理。
    """
    repo = tmp_path / "toy_repo"
    repo.mkdir()
    (repo / "calc.py").write_text(_BUGGY_CALC, encoding="utf-8")
    (repo / "test_calc.py").write_text(_TEST_CALC, encoding="utf-8")
    return repo


@pytest.fixture()
def task_of(toy_repo: Path) -> Task:
    """玩具任务：跑 pytest 修 add() 的运算符错误。"""
    return Task(
        repo_path=str(toy_repo),
        test_command=f"{sys.executable} -m pytest -q .",
        description="修复 add() 的运算符错误",
    )


def make_fixed_diff() -> str:
    """构造把 `return a - b` 改为 `return a + b` 的 unified diff。"""
    return (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )


def run_pytest(repo: Path) -> int:
    """在仓库目录跑一次 pytest 并返回退出码（e2e 断言测试是否真通过）。"""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "."],
        cwd=repo,
        capture_output=True,
        timeout=120,
    )
    return proc.returncode
