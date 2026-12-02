"""Unit：工具集动态收窄 + Windows 命令兼容（t007 轨迹暴露的两个结构问题）。"""

from pathlib import Path

from codefix.core.nodes import _narrow_repairer_schemas
from codefix.core.settings import Settings
from codefix.core.types import Step

_FULL_SCHEMAS = [
    {"type": "function", "function": {"name": n}}
    for n in ("read_file", "list_dir", "search_code", "git_diff", "git_status",
              "apply_patch", "write_file", "run_tests")
]


def _steps(specs: list[tuple[str, bool]]) -> list[Step]:
    """构造轨迹步：(tool, ok) → Step 列表。"""
    return [
        Step(idx=i, state="record", tool=tool, ok=ok) for i, (tool, ok) in enumerate(specs)
    ]


def test_narrow_after_enough_reads() -> None:
    """读过 ≥2 次且未写过 → 只留写工具与 run_tests。"""
    state = {
        "role": "repairer",
        "steps": _steps([("read_file", True), ("read_file", True)]),
    }
    schemas, note = _narrow_repairer_schemas(state, _FULL_SCHEMAS)
    names = {s["function"]["name"] for s in schemas}
    assert names == {"apply_patch", "write_file", "run_tests"}
    assert "只开放" in note


def test_no_narrow_before_enough_reads() -> None:
    """只读过 1 次 → 不收窄（信息可能还不够）。"""
    state = {"role": "repairer", "steps": _steps([("read_file", True)])}
    schemas, note = _narrow_repairer_schemas(state, _FULL_SCHEMAS)
    assert len(schemas) == len(_FULL_SCHEMAS) and note == ""


def test_no_narrow_after_write() -> None:
    """已经写过 → 不收窄（进入验证阶段，需要读结果）。"""
    state = {
        "role": "repairer",
        "steps": _steps(
            [("read_file", True), ("read_file", True), ("apply_patch", True)]
        ),
    }
    schemas, note = _narrow_repairer_schemas(state, _FULL_SCHEMAS)
    assert len(schemas) == len(_FULL_SCHEMAS) and note == ""


def test_no_narrow_when_registry_lacks_write_tools() -> None:
    """注册表异常（无写工具）→ 保持原样，避免把模型锁死。"""
    only_read = [s for s in _FULL_SCHEMAS
                 if s["function"]["name"] in ("read_file", "list_dir")]
    state = {
        "role": "repairer",
        "steps": _steps([("read_file", True), ("read_file", True)]),
    }
    schemas, note = _narrow_repairer_schemas(state, only_read)
    assert schemas == only_read and note == ""


def test_posix_command_translation(tmp_path: Path) -> None:
    """POSIX 命令（ls/cat/grep）在 Windows 上可用（实测 t007 白烧两步）。

    Args:
        tmp_path: pytest 临时目录（充当仓库根）。

    Returns:
        无（断言沙箱执行成功）。
    """
    import os

    if os.name != "nt":
        # 非 Windows 无需兼容层（POSIX 原生可用）
        return
    from codefix.sandbox import create_sandbox
    from codefix.sandbox.subprocess_sandbox import _translate_posix_to_cmd

    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    sb = create_sandbox(Settings().sandbox, str(tmp_path))
    for command in ("ls -la", "cat a.py", "grep -n x a.py"):
        result = sb.run(command, cwd=str(tmp_path), timeout=30)
        assert result.ok, f"{command} 应可执行: {result.stderr[:100]}"
    # 命令头映射的单元断言（不依赖平台）
    assert _translate_posix_to_cmd("ls -la").startswith("dir")
    assert _translate_posix_to_cmd("cat a.py") == "type a.py"
    assert _translate_posix_to_cmd("python -m pytest").startswith("python")
