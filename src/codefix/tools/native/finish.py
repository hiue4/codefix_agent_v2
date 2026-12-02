"""finish 工具——Agent 主动宣告任务完成（规格 §8.3）。

架构位置：本模块属于 tools/native/ 控制流工具层，上游是 build_registry 装配
与 execute 节点（meta["finish"]=True 是路由到 finalize 的信号位），下游依赖
core/types 的 ToolResult。

依赖边界：允许依赖标准库与 codefix.core.settings / codefix.core.types；
禁止依赖仓库文件系统与沙箱（本工具零副作用）——因此构造只收 settings，
签名与其它工具不同也无妨（规格 §8.3：finish 无路径/命令参数）。

关键概念：
    - 「finish 信号位」：meta["finish"]=True 告诉 execute 节点「Agent 主动
      收尾」——与「测试通过」共同构成 finalize 路由的两个触发来源（§8.6
      record 条件边：done 或 last_test_ok）。
    - 「总结即证据」：summary 会流进 RunResult.final_output 与 Dashboard
      展示——要求 Agent 在总结里交代改了什么、测试是否通过，防一句
      「修好了」的空洞收尾。
"""

from __future__ import annotations

from typing import Any

from codefix.core.settings import Settings
from codefix.core.types import ToolResult
from codefix.tools.base_tool import Tool


class FinishTool(Tool):
    """Agent 主动结束任务并提交最终总结。

    职责一句话：单 Agent 模式的正常终止入口（multiagent 模式由 supervisor
    的 FINISH 决策终止，不经过本工具）。
    关键属性：name='finish'；requires_approval=False（零副作用的控制流
    工具）；唯一参数 summary（必填非空字符串）。
    生命周期：build_registry 实例化（仅收 settings 保持装配统一），随 Run
    存活；实例无状态、跨仓库可复用。
    并发与可变状态：无内部状态。
    """

    name = "finish"
    description = "宣告任务完成并给出最终总结（改了什么、测试是否通过）；系统据此收尾。"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "任务总结：修改的文件、根因与验证结果"},
        },
        "required": ["summary"],
    }
    requires_approval = False

    def __init__(self, settings: Settings) -> None:
        """固化配置引用（与其它工具保持「构造收 settings」的统一风格）。

        一段话总述：build_registry 装配入口；本工具不消费仓库与沙箱，但
        统一收 settings 让装配代码不必按工具分叉构造调用。

        Args:
            settings: 全量配置（当前实现不读字段；保留引用便于未来按
                配置约束 summary 长度而不改构造签名）。

        Returns:
            无（构造器）。

        Raises:
            无。

        Side Effects:
            仅固化实例属性。

        Example:
            无（见 build_registry 的装配）。
        """
        self.settings = settings

    def run(self, **kwargs: Any) -> ToolResult:
        """产出 finish 信号位与总结。

        一段话总述：execute 节点调入；参数校验后直接返回带 meta["finish"]
        的成功结果——本工具是纯控制流，没有失败分支（除参数错误）。

        Args:
            summary: 最终总结（必填非空；空串/纯空白属于参数错误——空
                总结无法支撑 RunResult.final_output 的人读需求）。

        Returns:
            ToolResult(ok=True)，meta 含 finish=True 与 summary 原文；
            output 为「任务完成：{summary}」的回显。

        Raises:
            无（参数错误转 ok=False；意外异常由 registry.execute 兜底）。

        Side Effects:
            无（纯信号，落库与路由由上游 execute/record 节点完成）。

        Example:
            >>> tool = FinishTool(None)  # doctest 不可运行
            >>> tool.run(summary="修复了 add 的运算符").meta["finish"]
            True
        """
        summary = kwargs.get("summary")
        # 非空校验：见 Args 的 final_output 需求说明
        if not isinstance(summary, str) or not summary.strip():
            return ToolResult(ok=False, error="参数 summary 缺失或为空")
        # meta["finish"]=True 是 execute 节点判「Agent 主动结束」的信号位
        # （见模块 docstring「finish 信号位」）
        return ToolResult(
            ok=True,
            output=f"任务完成：{summary}",
            meta={"finish": True, "summary": summary},
        )
