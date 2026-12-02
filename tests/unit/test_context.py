"""Unit：无 RAG 上下文构建（traceback / repo_map / symbol_graph / manager）。"""

from pathlib import Path

import pytest

from codefix.context.manager import ContextManager
from codefix.context.repo_map import build_repo_map
from codefix.context.symbol_graph import build_symbol_graph, expand_from
from codefix.context.traceback_parser import parse_traceback
from codefix.core.settings import Settings
from codefix.core.types import Step, Task

# 真实 pytest 失败输出样例（t001 玩具仓库形状）
_PYTEST_OUTPUT = """\
============================= test session starts =============================
collected 1 item

test_calc.py F                                                            [100%]

================================== FAILURES ===================================
_________________________________ test_add ____________________________________

    def test_add():
>       assert add(2, 3) == 5
E       assert -1 == 5
E        +  where -1 = add(2, 3)

calc.py:2: in test_add
        return a - b
test_calc.py:4: AssertionError
=========================== short test summary info ============================
FAILED test_calc.py::test_add - assert -1 == 5
============================== 1 failed in 0.05s ==============================
"""


def test_parse_traceback_targets() -> None:
    """pytest 输出解析：targets 含失败测试文件与被测模块，error_line 非空。"""
    info = parse_traceback(_PYTEST_OUTPUT)
    assert "test_calc.py" in info.targets
    assert "calc.py" in info.targets
    # targets 去重保序
    assert len(info.targets) == len(set(info.targets))
    # error_line 非空：pytest 风格下是最后一条 E 详情行（含实际断言值）
    assert info.error_line != "" and "-1" in info.error_line


def test_parse_traceback_native_python() -> None:
    """原生 traceback（File "x", line N, in f）同样解析。"""
    output = (
        "Traceback (most recent call last):\n"
        '  File "calc.py", line 2, in add\n'
        "    return a - b\n"
        "ZeroDivisionError: division by zero\n"
    )
    info = parse_traceback(output)
    assert "calc.py" in info.targets
    assert "ZeroDivisionError" in info.error_line


def test_parse_traceback_garbage_no_crash() -> None:
    """无栈帧输出：targets 空但不抛错。"""
    info = parse_traceback("一切正常\n")
    assert info.targets == []


@pytest.fixture()
def sample_repo(tmp_path: Path) -> Path:
    """两文件依赖仓库：b.py import a.py（符号图有边可扩）。"""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "b.py").write_text(
        "from a import add\n\n\ndef twice(x):\n    return add(x, x)\n", encoding="utf-8"
    )
    (repo / "test_b.py").write_text(
        "from b import twice\n\n\ndef test_twice():\n    assert twice(2) == 4\n",
        encoding="utf-8",
    )
    return repo


def test_repo_map_contains_signatures(sample_repo: Path) -> None:
    """repo_map：函数签名进大纲，测试文件也收录。"""
    text = build_repo_map(str(sample_repo), max_files=50)
    assert "a.py" in text and "def add" in text
    assert "def twice" in text


def test_symbol_graph_edges_and_bfs(sample_repo: Path) -> None:
    """符号图：b.py 依赖 a.py；从 a 出发 BFS 一跳覆盖 b。"""
    graph = build_symbol_graph(str(sample_repo))
    assert "b.py" in graph and "a.py" in graph["b.py"]
    closure = expand_from(["a.py"], graph, hops=1)
    assert "a.py" in closure and "b.py" in closure


def test_context_manager_build_context(sample_repo: Path) -> None:
    """build_context 全流程：跑失败测试 → targets → files 含依赖文件。"""
    import subprocess
    import sys

    conf = Settings()

    def real_runner(command: str) -> str:
        """真实跑一次失败 pytest（test_twice 断言失败）。"""
        proc = subprocess.run(
            command, shell=True, cwd=sample_repo, capture_output=True, text=True, timeout=60
        )
        return proc.stdout + proc.stderr

    # 注意：twice(2)=add(2,2)=0 ≠ 4，测试确实失败
    manager = ContextManager(conf, real_runner)
    task = Task(repo_path=str(sample_repo), test_command=f"{sys.executable} -m pytest -q .")
    bundle = manager.build_context(task, str(sample_repo))
    assert "b.py" in bundle.files
    assert bundle.repo_map
    assert "FAILED" in bundle.notes or "assert" in bundle.notes


def test_context_manager_compact_rule_based() -> None:
    """compact：纯规则压缩、超预算丢最老步。"""
    conf = Settings()
    manager = ContextManager(conf, lambda cmd: "")
    steps = [
        Step(idx=i, state="record", tool="read_file", observation=f"obs-{i}" * 50)
        for i in range(10)
    ]
    text = manager.compact(steps, max_chars=300)
    assert len(text) <= 400  # 截断后近似上限（含步号头）
    assert "obs-9" in text  # 最新步保留
