"""Unit：工具集动态收窄（v2 触发条件）+ Windows 命令兼容。

v2 修正 v1 的洞（实测复盘发现）：v1 只数「成功读 ≥2 次」——读两个
无关文件也会被强制盲写。v2 要求读过**该读的东西**：同一文件重复确认
（确认循环）或指令/摘要里点名的文件。大仓库探索式读取不误杀。
"""

from pathlib import Path

from codefix.core.nodes import _narrow_repairer_schemas
from codefix.core.settings import Settings
from codefix.core.types import Step

_FULL_SCHEMAS = [
    {"type": "function", "function": {"name": n}}
    for n in ("read_file", "list_dir", "search_code", "git_diff", "git_status",
              "apply_patch", "write_file", "run_tests")
]


def _steps(specs: list[tuple[str, bool, str]]) -> list[Step]:
    """构造轨迹步：(tool, ok, path) 三元组 → Step 列表（path 进 args）。

    Args:
        specs: (工具名, 成败, 路径) 三元组列表；路径为空串时不写 args。

    Returns:
        带顺序 idx 的 Step 列表（模拟内层 record 落库的形状）。
    """
    return [
        Step(
            idx=i, state="record", tool=tool, ok=ok,
            args={"path": path} if path else {},
        )
        for i, (tool, ok, path) in enumerate(specs)
    ]


def _names(schemas: list[dict]) -> set[str]:
    """提取 schema 列表里的工具名集合。"""
    return {s["function"]["name"] for s in schemas}


# ── 触发条件 a：同一文件重复确认 → 收窄 ──────────────────────────────────


def test_narrow_on_same_file_re_read() -> None:
    """同一文件成功读 ≥2 次（确认循环）→ 收窄，且不依赖指令点名。"""
    state = {
        "role": "repairer",
        "steps": _steps([("read_file", True, "access.py"),
                         ("read_file", True, "access.py")]),
    }
    schemas, note = _narrow_repairer_schemas(state, _FULL_SCHEMAS)
    assert _names(schemas) == {"apply_patch", "write_file", "run_tests"}
    assert "只开放" in note


def test_narrow_path_prefix_normalization() -> None:
    """./access.py 与 access.py 视为同一文件 → 重复确认成立。"""
    state = {
        "role": "repairer",
        "steps": _steps([("read_file", True, "./access.py"),
                         ("read_file", True, "access.py")]),
    }
    schemas, note = _narrow_repairer_schemas(state, _FULL_SCHEMAS)
    assert "read_file" not in _names(schemas) and note


# ── 触发条件 b：指令点名的文件已读 → 收窄 ────────────────────────────────


def test_narrow_when_target_named_in_instruction() -> None:
    """指令点名 access.py 且已读它（加读了一个测试文件）→ 收窄。"""
    state = {
        "role": "repairer",
        "instruction": "修复 access.py 中的 off-by-one bug，不要改 test_access.py",
        "steps": _steps([("read_file", True, "access.py"),
                         ("read_file", True, "test_access.py")]),
    }
    schemas, note = _narrow_repairer_schemas(state, _FULL_SCHEMAS)
    assert _names(schemas) == {"apply_patch", "write_file", "run_tests"}
    assert "只开放" in note


def test_narrow_with_repo_prefixed_read_path() -> None:
    """模型带仓库前缀读目标文件（历史病灶）→ basename 匹配指令短名成立。"""
    state = {
        "role": "repairer",
        "instruction": "修复 access.py 中的 bug",
        "steps": _steps([
            ("read_file", True, "eval/benchmarks/repos/repo_007/access.py"),
            ("read_file", True, "test_access.py"),
        ]),
    }
    schemas, note = _narrow_repairer_schemas(state, _FULL_SCHEMAS)
    assert note and "read_file" not in _names(schemas)


# ── 不触发（v1 洞的回归用例 + 健康路径保护） ────────────────────────────


def test_no_narrow_for_two_irrelevant_reads() -> None:
    """v1 的洞：读了两个**无关**文件（指令点名的是别的）→ 不得强制盲写。"""
    state = {
        "role": "repairer",
        "instruction": "修复 access.py 中的 bug",
        "steps": _steps([("read_file", True, "other_a.py"),
                         ("read_file", True, "other_b.py")]),
    }
    schemas, note = _narrow_repairer_schemas(state, _FULL_SCHEMAS)
    assert schemas == _FULL_SCHEMAS and note == ""


def test_no_narrow_for_big_repo_exploration() -> None:
    """大仓库探索：5 个不同文件各读一次（无重复、无点名命中）→ 不收窄。"""
    state = {
        "role": "repairer",
        "instruction": "修复 utils/codec.py 的解码 bug（先摸清依赖）",
        "steps": _steps([
            ("read_file", True, f"module_{i}.py") for i in range(5)
        ]),
    }
    schemas, note = _narrow_repairer_schemas(state, _FULL_SCHEMAS)
    assert schemas == _FULL_SCHEMAS and note == ""


def test_no_narrow_before_enough_reads() -> None:
    """只读过 1 次 → 不收窄（信息不足）。"""
    state = {
        "role": "repairer",
        "instruction": "修复 access.py 中的 bug",
        "steps": _steps([("read_file", True, "access.py")]),
    }
    schemas, note = _narrow_repairer_schemas(state, _FULL_SCHEMAS)
    assert schemas == _FULL_SCHEMAS and note == ""


def test_no_narrow_after_write() -> None:
    """已有成功写调用 → 不收窄（进入验证阶段，读结果合法）。"""
    state = {
        "role": "repairer",
        "steps": _steps([("read_file", True, "access.py"),
                         ("read_file", True, "access.py"),
                         ("apply_patch", True, "access.py")]),
    }
    schemas, note = _narrow_repairer_schemas(state, _FULL_SCHEMAS)
    assert schemas == _FULL_SCHEMAS and note == ""


def test_no_narrow_when_registry_lacks_write_tools() -> None:
    """注册表异常（无写工具）→ 保持原样，避免把模型锁死。"""
    only_read = [s for s in _FULL_SCHEMAS
                 if s["function"]["name"] in ("read_file", "list_dir")]
    state = {
        "role": "repairer",
        "steps": _steps([("read_file", True, "access.py"),
                         ("read_file", True, "access.py")]),
    }
    schemas, note = _narrow_repairer_schemas(state, only_read)
    assert schemas == only_read and note == ""


# ── Windows 命令兼容（t007 轨迹暴露的第二个结构问题） ────────────────────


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
