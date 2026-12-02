"""run_command 工具——沙箱内执行任意命令（规格 §8.3）。

架构位置：本模块属于 tools/native/ 执行类工具层，上游是 build_registry 装配、
Guard（requires_approval=True → 人工审批；命令白/黑名单在 Guard 第 3 级），
下游依赖注入的 SandboxLike 沙箱（鸭子类型，运行时零 import codefix.sandbox）。

依赖边界：允许依赖标准库与 codefix.tools.base_tool / codefix.core.types；
禁止 subprocess.run 裸跑（规格 §8.2 硬约束：必须经沙箱——白/黑名单、超时、
环境变量隔离都靠沙箱层实现）；禁止 import codefix.sandbox。

关键概念：
    - 「经沙箱执行」：命令字符串原样交给 sandbox.run（cwd 固定仓库根、超时
      缺省取 sandbox.command_timeout_seconds）——白/黑名单与环境变量白名单
      透传都发生在沙箱层，工具层不重复实现、也不得绕过。
    - 「stderr 前缀行」：stderr 逐行加 "[stderr] " 前缀并进 output（约定见
      base_tool.merge_stdout_stderr）——pytest/编译器的关键信息常在 stderr。
"""

from __future__ import annotations

from typing import Any

from codefix.core.types import ToolResult
from codefix.tools.base_tool import (
    BaseNativeTool,
    command_result_to_tool_result,
)


class RunCommandTool(BaseNativeTool):
    """在沙箱中于仓库根执行任意 shell 命令（危险操作，需人工审批）。

    职责一句话：repairer 角色矩阵里的逃生通道——跑脚本/装依赖/看运行期
    行为等 read+patch 覆盖不了的取证与操作。
    关键属性：name='run_command'；requires_approval=True（Guard 第 4 级判
    NEED_APPROVAL + 命令黑白名单检查）；参数 command（必填）与 timeout
    （可选秒数）。
    生命周期：build_registry 按任务仓库实例化，随 Run 存活，跨仓库不可复用。
    并发与可变状态：无内部状态；每次 run 独立起一个沙箱子进程。
    """

    name = "run_command"
    description = "在沙箱内于仓库根目录执行命令并返回合并输出（需审批；Guard 另有命令白/黑名单）。"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "要执行的命令行"},
            "timeout": {"type": "integer", "description": "超时秒数；缺省用沙箱配置默认值"},
        },
        "required": ["command"],
    }
    requires_approval = True

    def run(self, **kwargs: Any) -> ToolResult:
        """经沙箱执行命令并转统一 ToolResult。

        一段话总述：execute 节点（Guard ALLOW + 审批通过后）调入；参数校验 →
        缺省超时 → sandbox.run → command_result_to_tool_result 统一转换。

        Args:
            command: 命令行字符串（空串/纯空白属于参数错误）。
            timeout: 超时秒数；缺省用 settings.sandbox.command_timeout_seconds
                （默认 120，规格 §9）；非正整数报错。

        Returns:
            ok =（exit_code==0 且未超时）；output 为 stdout + [stderr] 前缀行
            （已截断）；meta 含 exit_code / duration_ms / timed_out。
            失败时 output 仍完整带回——错误输出正是反思要分析的素材。

        Raises:
            无（沙箱返回值异常按鸭子缺省处理；意外异常由 registry.execute 兜底）。

        Side Effects:
            经沙箱起一个子进程执行任意命令（这是全部工具里副作用面最大的
            一个，故 requires_approval=True）。

        Example:
            >>> tool = RunCommandTool(repo_root, sandbox, settings)  # doctest 不可运行
            >>> tool.run(command="python -V").ok
            True
        """
        command = kwargs.get("command")
        # 参数校验：空命令没有执行意义，直接报错
        if not isinstance(command, str) or not command.strip():
            return ToolResult(ok=False, error="参数 command 缺失或为空")
        timeout = kwargs.get("timeout")
        # timeout 类型校验：bool 排除；正整数约束防「0 秒必超时」的自相矛盾
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1
        ):
            return ToolResult(ok=False, error="参数 timeout 必须是正整数（秒）")
        # 缺省超时来自配置（规格 §9 sandbox.command_timeout_seconds，默认 120s）
        effective_timeout = (
            timeout if timeout is not None else self.settings.sandbox.command_timeout_seconds
        )
        # 硬约束（规格 §8.2）：必须经沙箱执行，绝不 subprocess.run 裸跑——
        # 白/黑名单、环境隔离、强制超时都在沙箱层
        result = self.sandbox.run(command, cwd=str(self.repo_root), timeout=effective_timeout)
        # 统一转换：合并 stderr（[stderr] 前缀行）、截断、meta 填 exit_code 等
        return command_result_to_tool_result(
            result,
            max_output_chars=self.settings.agent.max_output_chars,
            error_prefix="命令",
        )
