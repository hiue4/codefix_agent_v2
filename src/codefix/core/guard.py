"""Guard 安全检查器（规格 §8.8）：预算 → 路径 → 测试文件保护 → 命令 → 审批 五级校验。

架构位置：本模块位于 core/ 编排层，上游是单图 guard 节点与 multiagent 子图
guard 节点（它们把 Guard.check 的返回值转成路由决策），下游只读 Settings 与
ToolRegistry（判 requires_approval 用）。不依赖 store/、cli/。

依赖边界：允许依赖 core/types.py、core/settings.py 与 tools/registry.py 的
类型（TYPE_CHECKING 导入）；禁止依赖 store/、sandbox/ 的实现。

关键概念：
    - 「校验顺序即优先级」：任一 DENY 即终止后续检查（短路）。预算排第一，
      因为预算耗尽时一切执行都无意义；审批排最后，因为它只是「转人工」而
      不是「拒绝」。
    - 「测试文件保护」：测试是唯一裁判（测试即奖励），所以改测试文件 =
      作弊。protect 策略下 auto 模式直接 DENY，manual 模式转人工确认。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

from codefix.core.settings import Settings
from codefix.core.types import GuardAction, GuardDecision, Usage

if TYPE_CHECKING:  # 仅类型注解用，运行时零依赖 tools/（避免 core→tools 反向耦合）
    from codefix.tools.registry import ToolRegistry

# 需要路径沙箱校验的工具（§8.8 第 2 条）：第一个参数名固定为 path
_PATH_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "write_file",
        "apply_patch",
        "list_dir",
        "git_restore",
        "git_status",
        "git_diff",
    }
)
# 需要命令白/黑名单校验的工具（§8.8 第 4 条）
_COMMAND_TOOLS: frozenset[str] = frozenset({"run_command", "run_tests"})
# 写类工具（测试文件保护的对象）：能改变仓库内容的工具
_WRITE_TOOLS: frozenset[str] = frozenset({"write_file", "apply_patch", "git_restore"})


class Guard:
    """预算/路径/命令/审批的统一守门人。

    关键属性：
        repo_root: 校验路径沙箱时的仓库根（Path，已 resolve）。
        test_file_policy: protect | allow，来自 settings.guard。
        interrupt_on: 需人工审批的工具名列表，来自 settings.graph。

    生命周期：由 AgentRunner 在每个 Run 开始时按仓库创建；Run 间不共享
    （repo_root 会变）。无可变跨调用状态，线程安全。
    """

    def __init__(
        self,
        settings: Settings,
        repo_root: str | Path,
        registry: ToolRegistry | None = None,
    ) -> None:
        """初始化守门人。

        Args:
            settings: 全量配置。
            repo_root: 目标仓库根路径；路径校验以它为边界。
            registry: 工具注册表（可空——判 requires_approval 时用；为 None
                时只依据 settings.graph.interrupt_on 判审批）。

        Returns:
            无（构造器；无可失败操作，配置值不合法由 Settings 校验层拦截）。
        """
        self.settings = settings
        self.repo_root = Path(repo_root).resolve()
        self.registry = registry

    # ── 五级校验主入口 ──────────────────────────────────────────────────────

    def check(self, tool_name: str, args: dict, usage: Usage) -> GuardDecision:
        """对待执行工具做五级校验，返回 ALLOW / DENY / NEED_APPROVAL。

        校验顺序（短路，任一 DENY 即返回）：
            1. 预算（步数 / token / 墙钟）
            2. 路径沙箱（_PATH_TOOLS 的 path 参数不得越出仓库）
            3. 测试文件保护（写类工具不得动测试文件，策略见 §8.8）
            4. 命令白/黑名单（run_command / run_tests）
            5. 审批判定（interrupt_on 或工具自带 requires_approval）

        Args:
            tool_name: 工具名。
            args: 工具参数 dict。
            usage: 当前全局预算账（多轮间由调用方维护同一实例）。

        Returns:
            GuardDecision；DENY 时 reason 说明给 Agent 看的拒绝原因。
        """
        # 第 1 级：预算——耗尽时任何执行都无意义，最先判
        exhausted, reason = self.is_exhausted(usage)
        if exhausted:
            return GuardDecision(GuardAction.DENY, f"预算耗尽: {reason}")

        # 第 2 级：路径沙箱——路径工具的目标必须在仓库内
        if tool_name in _PATH_TOOLS:
            decision = self._check_path(tool_name, args)
            if decision.denied:
                return decision

        # 第 3 级：测试文件保护——写类工具命中测试文件按策略处理
        if tool_name in _WRITE_TOOLS:
            decision = self._check_test_file_policy(tool_name, args)
            if decision is not None:
                return decision

        # 第 4 级：命令白/黑名单
        if tool_name in _COMMAND_TOOLS:
            decision = self._check_command(tool_name, args)
            if decision.denied:
                return decision

        # 第 5 级：审批判定——危险工具转人工，其余放行
        if self._needs_approval(tool_name):
            return GuardDecision(GuardAction.NEED_APPROVAL, f"危险工具 {tool_name} 需人工审批")
        return GuardDecision(GuardAction.ALLOW, "")

    # ── 预算 ────────────────────────────────────────────────────────────────

    def is_exhausted(self, usage: Usage) -> tuple[bool, str]:
        """判断预算是否耗尽（步数 / token / 墙钟三维度）。

        Args:
            usage: 当前预算账。

        Returns:
            (是否耗尽, 原因) 二元组；未耗尽时原因为空串。
            耗尽判定标准（§8.8 第 1 条）：
            steps ≥ agent.max_steps ｜ total_tokens ≥ agent.max_tokens ｜
            墙钟 ≥ agent.timeout_seconds。
        """
        agent = self.settings.agent
        # 步数维度：≥ 而不是 >，保证第 max_steps 步之后就不再执行
        if usage.steps >= agent.max_steps:
            return True, f"步数已达上限 {agent.max_steps}（当前 {usage.steps}）"
        if usage.total_tokens >= agent.max_tokens:
            return True, f"token 预算耗尽 {usage.total_tokens} ≥ {agent.max_tokens}"
        elapsed = time.time() - usage.started_at
        if elapsed >= agent.timeout_seconds:
            return True, f"墙钟超时 {int(elapsed)}s ≥ {agent.timeout_seconds}s"
        return False, ""

    def record(self, usage: Usage, tokens: int, *, steps: int = 1) -> Usage:
        """记账一次消耗（guard 放行后由 record 节点调用）。

        Args:
            usage: 预算账实例（就地累加）。
            tokens: 该步 token 总量（提示+补全）。
            steps: 步数增量（默认 1）。

        Returns:
            同一 usage 实例（链式书写用）。
        """
        usage.steps += steps
        usage.completion_tokens += tokens
        usage.elapsed_ms = int((time.time() - usage.started_at) * 1000)
        return usage

    # ── 路径沙箱 ────────────────────────────────────────────────────────────

    def _check_path(self, tool_name: str, args: dict) -> GuardDecision:
        """校验路径工具的目标路径在仓库内。

        Args:
            tool_name: 工具名（决定取哪个参数作为路径）。
            args: 工具参数；path 类工具的目标路径在 args["path"]
                （git_status/git_diff 允许省略 path = 整仓）。

        Returns:
            DENY（含原因）或 ALLOW。
        """
        raw = args.get("path", "")
        # git_status/git_diff 的 path 可省（看全仓）；空串天然合法
        if not raw and tool_name in ("git_status", "git_diff"):
            return GuardDecision(GuardAction.ALLOW, "")
        target = (self.repo_root / raw).resolve()
        # Windows 下 is_relative_to 对盘符不同的路径也返回 False，正合语义
        if not target.is_relative_to(self.repo_root):
            return GuardDecision(
                GuardAction.DENY,
                f"路径越界（禁止访问仓库外）: {raw} → {target}",
            )
        return GuardDecision(GuardAction.ALLOW, "")

    # ── 测试文件保护 ────────────────────────────────────────────────────────

    @staticmethod
    def is_test_file(rel_path: str) -> bool:
        """判断相对路径是否命中测试文件模式。

        Args:
            rel_path: 相对仓库根的路径（POSIX 或 Windows 分隔符均可）。

        Returns:
            命中 test_*.py / *_test.py / conftest.py 文件名，或位于 tests/
            目录（含 test/ 变体）时为 True。
        """
        normalized = rel_path.replace("\\", "/").lstrip("./")
        name = normalized.rsplit("/", 1)[-1]
        if name.startswith("test_") and name.endswith(".py"):
            return True
        if name.endswith("_test.py"):
            return True
        if name == "conftest.py":
            return True
        parts = normalized.split("/")
        return any(p in ("tests", "test") for p in parts[:-1])

    def _check_test_file_policy(self, tool_name: str, args: dict) -> GuardDecision | None:
        """按 test_file_policy 处理写类工具命中测试文件的情形。

        Args:
            tool_name: 写类工具名。
            args: 参数（路径在 args["path"]）。

        Returns:
            None 表示跳过本检查（allow 策略或未命中）；
            DENY（auto 模式命中）；NEED_APPROVAL（manual 模式命中）。
        """
        policy = self.settings.guard.test_file_policy
        # allow 策略：明确放弃保护，直接放行到下一级
        if policy == "allow":
            return None
        raw = str(args.get("path", ""))
        rel = raw.replace("\\", "/").lstrip("./")
        if not self.is_test_file(rel):
            return None
        # protect 策略分模式：auto 一票否决（写错误观察让 Agent 换方案）；
        # manual 转人工确认「是否真的要改测试」
        if self.settings.agent.approval == "manual":
            return GuardDecision(
                GuardAction.NEED_APPROVAL, f"{tool_name} 试图修改测试文件 {rel}，需人工确认"
            )
        return GuardDecision(
            GuardAction.DENY,
            f"禁止修改测试文件 {rel}（测试是唯一裁判，改测试视为作弊）",
        )

    # ── 命令白/黑名单 ────────────────────────────────────────────────────────

    def _check_command(self, tool_name: str, args: dict) -> GuardDecision:
        """校验命令工具的命令串：黑名单子串优先，再白名单精确匹配命令头。

        Args:
            tool_name: run_command / run_tests。
            args: 参数；命令在 args["command"]（run_tests 缺省用默认测试命令，
                天然可信，跳过白名单只查黑名单）。

        Returns:
            DENY（黑名单命中或白名单外）或 ALLOW。
        """
        sandbox = self.settings.sandbox
        command = str(args.get("command", ""))
        if not command:
            # run_tests 不带 command = 用 Runner 注入的默认测试命令
            if tool_name == "run_tests":
                return GuardDecision(GuardAction.ALLOW, "")
            return GuardDecision(GuardAction.DENY, "命令为空")

        # 黑名单子串匹配优先于白名单：先排雷再看是否可信
        lowered = command.lower()
        for denied in sandbox.denied_commands:
            if denied.lower() in lowered:
                return GuardDecision(
                    GuardAction.DENY, f"命令命中黑名单（安全红线）: {command!r} ⊇ {denied!r}"
                )

        # run_tests 的默认命令（空 command）已在上面放行；带自定义 command 时同样走白名单
        # 命令头提取：直接空白切分 + 剥引号——不用 shlex（posix 模式会把
        # Windows 路径的反斜杠当转义符吃掉，"C:\x\python.exe" 变成 "C:xpython.exe"）
        head = command.split()[0].strip('"').strip("'")
        head_name = head.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        # 剥 .exe/.bat/.cmd 后缀再对白名单精确匹配（Windows 可执行后缀）
        lowered_head = head_name.lower()
        for suffix in (".exe", ".bat", ".cmd", ".com"):
            if lowered_head.endswith(suffix):
                head_name = head_name[: -len(suffix)]
                break
        # python -m pytest 的头是 python，白名单含 python 即放行
        allowed = {a.lower() for a in sandbox.allowed_commands}
        if head_name.lower() not in allowed:
            return GuardDecision(
                GuardAction.DENY,
                f"命令 {head_name!r} 不在白名单 {sorted(allowed)} 内",
            )
        return GuardDecision(GuardAction.ALLOW, "")

    # ── 审批判定 ────────────────────────────────────────────────────────────

    def _needs_approval(self, tool_name: str) -> bool:
        """判定工具是否需要人工审批。

        Args:
            tool_name: 工具名。

        Returns:
            settings.graph.interrupt_on 名单内，或 registry 标记
            requires_approval 时为 True。
        """
        if tool_name in self.settings.graph.interrupt_on:
            return True
        if self.registry is not None:
            return self.registry.requires_approval(tool_name)
        return False
