"""Unit：工具注册表与原生工具（含 diff 应用器，规格 §8.2/§8.3/§15）。"""

from pathlib import Path
from typing import Any

import pytest

from codefix.core.settings import Settings
from codefix.sandbox import CommandResult, Sandbox
from codefix.tools import build_registry
from codefix.tools.base_tool import Tool
from codefix.tools.registry import ToolRegistry


class _EchoTool(Tool):
    """测试用工具：回显参数，requires_approval 可控。"""

    name = "echo"
    description = "回显"
    input_schema: dict[str, Any] = {"type": "object", "properties": {"text": {"type": "string"}}}

    def __init__(self, approval: bool = False) -> None:
        self.requires_approval = approval

    def run(self, **kwargs: Any) -> Any:
        from codefix.core.types import ToolResult

        return ToolResult(ok=True, output=str(kwargs.get("text", "")))


class _BoomTool(Tool):
    """测试用工具：永远抛异常（验证 execute 的兜底转换）。"""

    name = "boom"
    description = "爆炸"
    input_schema: dict[str, Any] = {"type": "object", "properties": {}}

    def run(self, **kwargs: Any) -> Any:
        raise RuntimeError("炸了")


def test_registry_register_get_schemas() -> None:
    """注册 → get / schemas（OpenAI function 格式）/ list_names。"""
    registry = ToolRegistry()
    registry.register(_EchoTool())
    assert registry.get("echo").name == "echo"
    schema = registry.schemas()[0]
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "echo"
    assert registry.list_names() == ["echo"]


def test_registry_namespaced_register() -> None:
    """命名空间工具名：f"{namespace}.{name}"（MCP 服务器场景）。"""
    registry = ToolRegistry()
    registry.register(_EchoTool(), namespace="mcp_server")
    assert "mcp_server.echo" in registry.list_names()
    assert registry.get("mcp_server.echo").name == "echo"


def test_registry_schemas_for_filters() -> None:
    """schemas_for：按名单过滤（角色工具视图的底层机制）。"""
    registry = ToolRegistry()
    registry.register(_EchoTool())
    registry.register(_BoomTool())
    names = [s["function"]["name"] for s in registry.schemas_for(["echo"])]
    assert names == ["echo"]


def test_registry_execute_captures_exceptions() -> None:
    """execute：工具内部异常 → ToolResult(ok=False)，绝不外抛（§8.2）。"""
    registry = ToolRegistry()
    registry.register(_BoomTool())
    result = registry.execute("boom", {})
    assert result.ok is False
    assert "炸了" in result.error


def test_registry_execute_unknown_tool() -> None:
    """execute：未知工具名 → ok=False。"""
    registry = ToolRegistry()
    result = registry.execute("nope", {})
    assert result.ok is False


def test_registry_requires_approval_flag() -> None:
    """requires_approval：工具自带标记生效。"""
    registry = ToolRegistry()
    registry.register(_EchoTool(approval=True))
    assert registry.requires_approval("echo") is True


# ── 原生工具 + 沙箱集成（玩具仓库） ───────────────────────────────────────────


class _RealSubprocessSandbox(Sandbox):
    """轻量直通沙箱：直接 subprocess 跑（避开 create_sandbox 的配置分支）。"""

    name = "fake"

    def available(self) -> bool:
        return True

    def run(self, command: str, *, cwd: str, timeout: int = 120) -> CommandResult:
        import subprocess
        import time

        started = time.monotonic()
        proc = subprocess.run(
            command, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
        return CommandResult(
            ok=proc.returncode == 0,
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            timed_out=False,
            duration_ms=int((time.monotonic() - started) * 1000),
        )


@pytest.fixture()
def registry(toy_repo: Path) -> ToolRegistry:
    """玩具仓库上的全量注册表。"""
    conf = Settings()
    conf.sandbox.type = "subprocess"
    from codefix.sandbox import create_sandbox

    sandbox = create_sandbox(conf.sandbox, str(toy_repo))
    return build_registry(
        repo_root=str(toy_repo),
        sandbox=sandbox,
        settings=conf,
        test_command="python -m pytest -q .",
    )


def test_read_file_with_line_range(registry: ToolRegistry) -> None:
    """read_file：行号范围读取。"""
    result = registry.execute("read_file", {"path": "calc.py", "start_line": 1, "end_line": 1})
    assert result.ok and "def add" in result.output


def test_read_file_path_escape(registry: ToolRegistry) -> None:
    """read_file：仓库外路径 → 工具层兜底拒绝（主防线在 Guard）。"""
    result = registry.execute("read_file", {"path": "../calc.py"})
    assert result.ok is False


def test_apply_patch_minimal_change(registry: ToolRegistry, toy_repo: Path) -> None:
    """apply_patch：unified diff 精确应用 + meta 含 diff 证据。"""
    diff = (
        "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n-    return a - b\n+    return a + b\n"
    )
    result = registry.execute("apply_patch", {"path": "calc.py", "diff": diff})
    assert result.ok, result.error
    assert "return a + b" in (toy_repo / "calc.py").read_text(encoding="utf-8")
    assert result.meta.get("diff")


def test_apply_patch_declared_counts_wrong_still_applies(
    registry: ToolRegistry, toy_repo: Path
) -> None:
    """行数声明写错（-1,5 +1,5 实际 5旧/6新）→ 以正文为准照样应用。

    实测教训（t012 四轮钉子户）：LLM 常把 @@ 头的行数声明写错一两个，
    但正文内容是对的；旧实现严格拒绝 + temperature=0 原样重发 = 永久
    卡死。GNU patch 同样以正文为准。
    """
    diff = (
        "--- a/calc.py\n+++ b/calc.py\n@@ -1,5 +1,5 @@\n"   # 声明 5/5
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
        "+\n"                                                   # 正文实际 2新 → 与声明不符
    )
    result = registry.execute("apply_patch", {"path": "calc.py", "diff": diff})
    assert result.ok, result.error
    content = (toy_repo / "calc.py").read_text(encoding="utf-8")
    assert "return a + b" in content


def test_apply_patch_codex_shell(registry: ToolRegistry, toy_repo: Path) -> None:
    """Codex 外壳格式：*** Begin/End Patch + *** Update File 剥壳后应用。

    实测样本（run-b149e483205a）：模型连续 4 次发这种格式全部被拒，
    外壳之内其实已是本应用器支持的紧凑 @@ 格式。
    """
    diff = (
        "*** Begin Patch\n"
        "*** Update File: calc.py\n"
        "@@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
        "*** End Patch\n"
    )
    result = registry.execute("apply_patch", {"path": "calc.py", "diff": diff})
    assert result.ok, result.error
    assert "return a + b" in (toy_repo / "calc.py").read_text(encoding="utf-8")


def test_apply_patch_codex_shell_without_hunk_header(registry: ToolRegistry) -> None:
    """Codex 外壳且无 @@ 头：正文行仍需可解析（上下文/±行）。

    Returns:
        无（断言工具返回失败——纯外壳无正文是不可应用的空补丁）。
    """
    diff = "*** Begin Patch\n*** End Patch\n"
    result = registry.execute("apply_patch", {"path": "calc.py", "diff": diff})
    assert result.ok is False
    assert "未找到" in result.error or "hunk" in result.error


def test_apply_patch_compact_header(registry: ToolRegistry, toy_repo: Path) -> None:
    """apply_patch：紧凑 @@ 头（无行号，SWE-bench 风格）全文唯一匹配定位。

    实测教训（run-276d4fdb31b5）：DeepSeek 输出 `@@` 无行号头，旧实现
    判「格式非法」后模型陷入读文件死循环。
    """
    diff = (
        "@@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )
    result = registry.execute("apply_patch", {"path": "calc.py", "diff": diff})
    assert result.ok, result.error
    assert "return a + b" in (toy_repo / "calc.py").read_text(encoding="utf-8")


def test_apply_patch_compact_ambiguous_rejected(registry: ToolRegistry, toy_repo: Path) -> None:
    """紧凑头全文匹配不唯一 → 拒绝盲改（宁可失败也不改错同名块）。"""
    (toy_repo / "calc.py").write_text(
        "def add(a, b):\n    return a - b\n\n\ndef add2(a, b):\n    return a - b\n",
        encoding="utf-8",
    )
    # 上下文只有一行且在文件里出现两次 → 拒绝
    diff = "@@\n-    return a - b\n+    return a + b\n"
    result = registry.execute("apply_patch", {"path": "calc.py", "diff": diff})
    assert result.ok is False
    assert "拒绝盲改" in result.error


def test_apply_patch_compact_pure_add_needs_context(registry: ToolRegistry) -> None:
    """紧凑头纯新增（无上下文锚点）→ 明确报错要求补上下文。"""
    diff = "@@\n+brand_new_line\n"
    result = registry.execute("apply_patch", {"path": "calc.py", "diff": diff})
    assert result.ok is False
    assert "上下文" in result.error


def test_apply_patch_conflict_fails(registry: ToolRegistry) -> None:
    """apply_patch：上下文不匹配 → ok=False 且失败原因可见。"""
    diff = (
        "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n"
        " def not_exist(a, b):\n-    return a - b\n+    return a + b\n"
    )
    result = registry.execute("apply_patch", {"path": "calc.py", "diff": diff})
    assert result.ok is False
    assert result.error  # 失败原因必须可读（供反思换策略）


def test_write_file_generates_diff(registry: ToolRegistry, toy_repo: Path) -> None:
    """write_file：整文件写入并生成 unified diff 证据。"""
    result = registry.execute(
        "write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}
    )
    assert result.ok
    assert "+" in result.meta.get("diff", "")
    assert "a + b" in (toy_repo / "calc.py").read_text(encoding="utf-8")


def test_write_file_test_target_with_meta(registry: ToolRegistry, toy_repo: Path) -> None:
    """write_file：写测试文件在工具层允许（保护在 Guard，AC15 已单测）。"""
    result = registry.execute("write_file", {"path": "test_calc.py", "content": "# x\n"})
    assert result.ok


def test_search_code_substring(registry: ToolRegistry) -> None:
    """search_code：子串搜索命中目标行。"""
    result = registry.execute("search_code", {"pattern": "return a - b"})
    assert result.ok and "calc.py" in result.output


def test_search_code_regex(registry: ToolRegistry) -> None:
    """search_code：regex=True 时按正则搜索。"""
    pattern = r"return a \+ b|return a - b"
    result = registry.execute("search_code", {"pattern": pattern, "regex": True})
    assert result.ok and "calc.py" in result.output


def test_list_dir_tree(registry: ToolRegistry) -> None:
    """list_dir：目录树列出文件。"""
    result = registry.execute("list_dir", {"path": "."})
    assert result.ok and "calc.py" in result.output and "test_calc.py" in result.output


def test_run_tests_reports_test_ok(registry: ToolRegistry) -> None:
    """run_tests：meta.test_ok 语义（此刻仓库带 bug → False）。"""
    result = registry.execute("run_tests", {})
    assert "test_ok" in result.meta
    assert result.meta["test_ok"] is False


def test_run_command_unknown_binary_fails(registry: ToolRegistry) -> None:
    """run_command：不存在的可执行 → 沙箱返回失败结果（转错误观察）。"""
    result = registry.execute("run_command", {"command": "definitely_no_such_cmd_xyz --v"})
    assert result.ok is False


def test_run_command_allowed_executes(registry: ToolRegistry) -> None:
    """run_command：白名单内命令经沙箱执行成功（here 经 Guard 才到达这里）。"""
    import sys

    result = registry.execute(
        "run_command", {"command": f'"{sys.executable}" -c "print(41+1)"'}
    )
    assert result.ok is True
    assert "42" in result.output


def test_finish_tool(registry: ToolRegistry) -> None:
    """finish：meta.finish 标记 + summary 透传。"""
    result = registry.execute("finish", {"summary": "done"})
    assert result.ok and result.meta.get("finish") is True


def test_output_truncation(toy_repo: Path) -> None:
    """输出截断：超长输出按 agent.max_output_chars 截断（§8.2）。"""
    conf = Settings()
    conf.agent.max_output_chars = 200
    from codefix.sandbox import create_sandbox

    sandbox = create_sandbox(conf.sandbox, str(toy_repo))
    reg = build_registry(repo_root=str(toy_repo), sandbox=sandbox, settings=conf,
                         test_command="python -m pytest -q .")
    long_content = "x" * 5000
    (toy_repo / "big.py").write_text(long_content, encoding="utf-8")
    result = reg.execute("read_file", {"path": "big.py"})
    assert len(result.output) <= 400  # 截断后远小于原文
