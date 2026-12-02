"""run_tests 工具——沙箱内跑测试命令（规格 §8.3，测试即奖励）。

架构位置：本模块属于 tools/native/ 执行类工具层，上游是 build_registry 装配
（test_command 由 AgentRunner 从 Task.test_command 注入）与 execute 节点
（meta["test_ok"] 是全图成功判定的信号源，§8.6 execute 行为），下游依赖注入
的 SandboxLike 沙箱（鸭子类型，运行时零 import codefix.sandbox）。

依赖边界：允许依赖标准库与 codefix.tools.base_tool / codefix.core.types；
禁止 subprocess.run 裸跑（规格 §8.2：必须经沙箱）；禁止 import codefix.sandbox。

关键概念：
    - 「测试即奖励」：meta["test_ok"] =（exit_code==0 且未超时）是整条图判定
      「修复成功」的唯一客观信号（规格 §1.2）——execute 节点读它更新状态
      的 last_test_ok，reflect 与 finalize 消费。
    - 「命令覆盖优先级」：显式参数 command > 构造时注入的任务 test_command
      ——diagnose 节点先跑一次失败测试取证，后续轮次用同一工具复跑即可。
    - 「失败也是有效观察」：测试失败时 ok=False 但 output 完整带回（含
      [stderr] 前缀的 pytest traceback）——这正是 diagnose/reflect 要分析
      的素材，绝不能吞。
"""

from __future__ import annotations

from typing import Any

from codefix.core.settings import Settings
from codefix.core.types import ToolResult
from codefix.tools.base_tool import (
    BaseNativeTool,
    SandboxLike,
    command_result_to_tool_result,
)


class RunTestsTool(BaseNativeTool):
    """在沙箱内运行测试命令；无需人工审批（只读取证性质）。

    职责一句话：diagnose / repairer / locator 三方共用的验证入口——跑
    测试命令并把 exit_code 语义化为 test_ok。
    关键属性：name='run_tests'；requires_approval=False（测试命令来自任务
    定义且只读取证；任意命令请走 run_command，那里有审批与黑白名单）；
    参数 command（可选覆盖）与 timeout（可选秒数）；构造时额外接收
    test_command（任务的缺省测试命令）。
    生命周期：build_registry 按任务仓库实例化（test_command 从 Task 注入），
    随 Run 存活，跨仓库不可复用。
    并发与可变状态：无内部状态；每次 run 独立起一个沙箱子进程。
    """

    name = "run_tests"
    description = "在沙箱内运行测试命令（缺省用任务测试命令）；meta.test_ok 是成功判定的唯一信号。"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "测试命令；缺省用任务定义的测试命令"},
            "timeout": {"type": "integer", "description": "超时秒数；缺省用沙箱配置默认值"},
        },
        "required": [],
    }
    requires_approval = False

    def __init__(
        self,
        repo_root: str,
        sandbox: SandboxLike,
        settings: Settings,
        test_command: str,
    ) -> None:
        """初始化并固化任务的缺省测试命令。

        一段话总述：build_registry 装配时把 Task.test_command 传进来——
        工具不认识 Task 对象，只拿字符串，保持与上游数据模型解耦。

        Args:
            repo_root: 任务仓库根目录（复用基类的 resolve 固化）。
            sandbox: 沙箱鸭子类型对象（集成层注入）。
            settings: 全量配置（消费 max_output_chars 与 command_timeout_seconds）。
            test_command: 任务定义的测试命令（如 "python -m pytest -q ."）；
                允许空串——此时 run 必须显式传 command 才能执行。

        Returns:
            无（构造器）。

        Raises:
            无。

        Side Effects:
            仅固化实例属性；不触碰文件系统。

        Example:
            无（见 build_registry 的装配）。
        """
        # 复用基类：仓库根 / 沙箱 / 配置三件套与其它原生工具一致
        super().__init__(repo_root, sandbox, settings)
        self.test_command = test_command

    def run(self, **kwargs: Any) -> ToolResult:
        """经沙箱跑测试并语义化结果。

        一段话总述：execute 节点调入；覆盖优先级「显式 command > 任务
        test_command」（见模块 docstring）；执行后除统一转换外，额外把
        meta["test_ok"] 语义化——这是全图成功判定的信号位。

        Args:
            command: 本次要跑的测试命令；缺省用构造时的 test_command。
            timeout: 超时秒数；缺省用 sandbox.command_timeout_seconds。

        Returns:
            meta 必含 test_ok（exit_code==0 且未超时）与 exit_code；ok 同样
            按 exit_code 语义化——测试失败时 ok=False 但 output 完整带回
            （含 [stderr] 前缀的 traceback），供 diagnose/reflect 分析。

        Raises:
            无（沙箱返回值异常按鸭子缺省处理；意外异常由 registry.execute 兜底）。

        Side Effects:
            经沙箱起一个子进程跑测试（会执行仓库内代码）。

        Example:
            >>> tool = RunTestsTool(repo_root, sandbox, settings, "pytest -q .")  # doctest 不可运行
            >>> tool.run().meta["test_ok"]
            True
        """
        command = kwargs.get("command")
        # 覆盖优先级：显式参数优先；空串/纯白白的显式参数视同未传（LLM 常见
        # 的占位传参，回退缺省比硬拒更贴近意图）
        effective = (
            command
            if isinstance(command, str) and command.strip()
            else self.test_command
        )
        # 两者皆空：无法执行——明确报错而不是猜一条命令
        if not effective or not effective.strip():
            return ToolResult(
                ok=False,
                error="未提供测试命令，且构造时未传入缺省 test_command",
            )
        timeout = kwargs.get("timeout")
        # timeout 类型校验：与 run_command 同一约束（见其 Args 说明）
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1
        ):
            return ToolResult(ok=False, error="参数 timeout 必须是正整数（秒）")
        # 缺省超时来自配置（规格 §9，默认 120s）
        effective_timeout = (
            timeout if timeout is not None else self.settings.sandbox.command_timeout_seconds
        )
        # 硬约束（规格 §8.2）：必须经沙箱执行，绝不 subprocess.run 裸跑
        result = self.sandbox.run(effective, cwd=str(self.repo_root), timeout=effective_timeout)
        # 统一转换：error_prefix 用「测试」，观察文本一眼可辨来源
        tool_result = command_result_to_tool_result(
            result,
            max_output_chars=self.settings.agent.max_output_chars,
            error_prefix="测试",
        )
        # 「测试即奖励」信号位：exit_code==0 且未超时 → True；execute 节点
        # 据此更新状态 last_test_ok，reflect / finalize 消费它
        tool_result.meta["test_ok"] = tool_result.ok
        return tool_result
