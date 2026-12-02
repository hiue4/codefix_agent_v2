"""工具注册表——名字到 Tool 实例的唯一映射与统一执行入口（规格 §8.2）。

架构位置：本模块属于 tools/ 模块的中枢，上游是 tools/__init__.py 的
build_registry（唯一装配点）、core/agents/roles.py 的 build_role_registry
（schemas_for 按角色过滤实现权限隔离）与 core/nodes.py 的 execute 节点
（execute 方法是所有工具调用的唯一执行入口）；下游依赖 base_tool 的
Tool 抽象与 schema 格式化函数。注册表不知道任何具体工具实现（依赖倒置）。

依赖边界：允许依赖标准库与 codefix.tools.base_tool / codefix.core.types；
禁止 import tools/native 下任何具体工具（防止中枢反向耦合实现细节）；
禁止 import codefix.sandbox（沙箱早已被注入进 Tool 实例，注册表无需感知）。

关键概念：
    - 「命名空间」：register(tool, namespace=...) 时注册键变为
      f"{namespace}.{tool.name}"——MCP 外部工具靠它避免与原生工具重名冲突
      （规格 §8.2：注册名冲突用命名空间解决）。
    - 「异常即观察」：execute 把一切异常（参数缺失 / 工具内部错误 / 沙箱
      崩溃）转成 ToolResult(ok=False)——单次工具失败只产生一条错误观察反馈
      给反思节点，绝不炸掉整条 LangGraph 图（规格 §14 的降级原则）。
    - 「fail-safe 审批」：requires_approval 对未注册工具名返回 True——未知
      工具宁可多要一次人工审批，也不静默放行。
"""

from __future__ import annotations

from codefix.core.types import ToolResult
from codefix.tools.base_tool import Tool, function_schema


class ToolRegistry:
    """工具注册表：注册、查询、schema 输出与统一执行。

    职责一句话：Agent 可见工具的全部事实（名字 → 实例 → schema → 审批
    标记 → 执行）的唯一权威记录，execute 节点与角色过滤都只认它。
    关键属性：内部 _tools 字典（注册键 → Tool 实例，插入序即 schemas()
    输出序）；无其它可变状态。
    生命周期：由 build_registry / build_role_registry 创建，随一次 Run 存活；
    注册完成后约定不再变更（schemas 在 decide 节点每步都读，稳定即缓存友好）。
    并发与可变状态：纯内存字典，假定单线程注册、单线程执行（LangGraph 节点
    串行）；如未来并行执行工具需外部加锁。
    """

    def __init__(self) -> None:
        """初始化空注册表。

        一段话总述：构造一个不含任何工具的注册表；装配由 build_registry
        逐个 register 完成（拆开构造与装配便于测试与角色视图构造）。

        Args:
            无。

        Returns:
            无（构造器）。

        Raises:
            无。

        Side Effects:
            仅创建内部字典，不触碰文件系统与进程。

        Example:
            >>> ToolRegistry().list_names()
            []
        """
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool, *, namespace: str | None = None) -> None:
        """注册一个工具；带命名空间时注册键为 f"{namespace}.{tool.name}"。

        一段话总述：build_registry 装配原生工具、MCPClientManager.register_into
        装配外部工具的唯一入口；注册键是后续 get/execute/schemas_for 的寻址名。

        Args:
            tool: 已实例化的 Tool（原生或 MCPToolAdapter）。
            namespace: 可选命名空间；MCP 工具传 server 名防重名（规格 §8.2
                「工具注册名冲突时用命名空间」），原生工具传 None。

        Returns:
            无。

        Raises:
            ValueError: 注册键已存在——重复注册几乎必然是装配 bug 或命名冲突，
            立刻炸比静默覆盖更安全（覆盖会让前一工具的所有引用凭空消失）。

        Side Effects:
            向内部字典写入一个键值对（不可回滚，除非重建注册表）。

        Example:
            >>> from codefix.tools.native.finish import FinishTool
            >>> reg = ToolRegistry()
            >>> reg.register(FinishTool(None))
            >>> reg.list_names()
            ['finish']
        """
        # 命名空间拼装：MCP 工具的注册键带 server 前缀，天然与原生工具隔离
        key = tool.name if namespace is None else f"{namespace}.{tool.name}"
        # 重名直接拒绝：见 Raises 说明
        if key in self._tools:
            raise ValueError(f"工具注册名冲突: {key}（外部工具请用 namespace 隔离）")
        self._tools[key] = tool

    def get(self, name: str) -> Tool:
        """按注册键取工具实例。

        一段话总述：需要直接操作工具实例（如读取 description）时的查询
        入口；执行路径请走 execute（带异常兜底）。

        Args:
            name: 注册键（原生工具名或 "server.tool" 形式的命名空间键）。

        Returns:
            对应的 Tool 实例（同一实例，注册表不克隆）。

        Raises:
            KeyError: 名字未注册——消息附可用名清单，便于定位角色矩阵 /
                装配代码的笔误。

        Side Effects:
            无。

        Example:
            无（见 register 的 Example）。
        """
        try:
            return self._tools[name]
        except KeyError:
            # 未知名：带可用清单抛出，别让调用方对着一串裸名字猜
            raise KeyError(
                f"未注册的工具: {name}（已注册: {', '.join(self._tools) or '无'}）"
            ) from None

    def schemas(self) -> list[dict]:
        """输出全部工具的 OpenAI function-calling schema 列表。

        一段话总述：decide 节点把它直接作为 LLM 的 tools 参数；顺序即注册
        顺序（dict 保序），保证不同 Run 的提示词稳定可复现。

        Args:
            无。

        Returns:
            每项形如 {"type": "function", "function": {"name", "description",
            "parameters"}}；命名空间工具的 name 字段即完整注册键。

        Raises:
            无。

        Side Effects:
            无（每次重建列表，调用方可安全修改）。

        Example:
            无（依赖已注册工具，见 build_registry）。
        """
        # 逐项格式化：注册键（而非 tool.name）才是 LLM 回传的调用名
        return [
            function_schema(key, tool.description, tool.input_schema)
            for key, tool in self._tools.items()
        ]

    def schemas_for(self, names: list[str]) -> list[dict]:
        """按名字子集输出 schema 列表（角色权限隔离的实现材料）。

        一段话总述：build_role_registry 用它构造「角色专属视图」——locator
        从这里就根本拿不到 write_file 的 schema（从源头杜绝越权，规格
        §4.3 第 3 条），比先全量下发再运行时拦截干净。

        Args:
            names: 注册键列表（按调用方给定的顺序输出；ROLE_TOOLS 矩阵顺序）。

        Returns:
            命中工具的 schema 列表；未注册的名字静默跳过——缺失工具会在
            execute 时给出明确错误，这里不炸是为了让矩阵笔误不阻断装配。

        Raises:
            无。

        Side Effects:
            无。

        Example:
            无（见 build_role_registry 的集成测试）。
        """
        out: list[dict] = []
        for name in names:
            tool = self._tools.get(name)
            # 名字未注册：跳过（见 Args 说明的取舍）
            if tool is None:
                continue
            out.append(function_schema(name, tool.description, tool.input_schema))
        return out

    def execute(self, name: str, args: dict) -> ToolResult:
        """统一执行入口：查名 → 调 run → 一切异常转错误观察。

        一段话总述：execute 节点（§8.6）与 diagnose 的 test_runner 的唯一
        工具调用路径——Guard 判 ALLOW 之后才到达这里；本方法保证任何工具
        崩溃只产出一条 ok=False 的观察，绝不把异常抛回图（规格 §14）。

        Args:
            name: 注册键。
            args: LLM 生成的参数字典；非 dict 直接转参数错误观察。

        Returns:
            工具的 ToolResult；未知工具 / 参数不匹配 / 工具内部异常一律转
            ToolResult(ok=False, error="...")，error 文案可直接给 LLM 反思。

        Raises:
            无（本方法契约就是「绝不抛」）。

        Side Effects:
            执行目标工具的全部副作用（写文件 / 起子进程等）。

        Example:
            无（见 native 各工具的冒烟验证）。
        """
        # 未知工具：先于执行返回，避免 KeyError 混进错误文案
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                ok=False,
                error=f"未知工具: {name}（已注册: {', '.join(self._tools) or '无'}）",
            )
        # args 类型防御：LLM 偶发把参数包成别的形状，直接给可读错误
        if not isinstance(args, dict):
            return ToolResult(ok=False, error=f"工具参数必须是 dict，实际是 {type(args).__name__}")
        try:
            return tool.run(**args)
        except Exception as exc:  # noqa: BLE001 —— 契约要求吞掉一切异常（见 docstring）
            # str(e) 可能为空（如裸 raise）：回退 repr 保证错误文案非空可读
            message = str(exc) or repr(exc)
            return ToolResult(ok=False, error=f"{type(exc).__name__}: {message}")

    def requires_approval(self, name: str) -> bool:
        """查询某工具是否需要人工审批。

        一段话总述：Guard 第 4 级判定的输入之一（§8.8 第 5 条）——工具自带
        的 requires_approval 标记与 graph.interrupt_on 列表取并集。

        Args:
            name: 注册键。

        Returns:
            工具的 requires_approval 布尔值；**未注册的名字返回 True**——
            fail-safe：未知能力宁可多一次人工确认，也不静默放行。

        Raises:
            无。

        Side Effects:
            无。

        Example:
            无（见 Guard 集成测试）。
        """
        tool = self._tools.get(name)
        # 未注册：按危险处理（fail-safe，见 Returns）
        if tool is None:
            return True
        # getattr 兜底：协议外的实现漏定义标记时按 False 之外的安全值处理
        return bool(getattr(tool, "requires_approval", False))

    def list_names(self) -> list[str]:
        """列出全部注册键（插入序）。

        一段话总述：诊断与日志用——CLI 的 Overview 页与错误消息里的
        「可用工具清单」都来自这里。

        Args:
            无。

        Returns:
            注册键字符串列表的浅拷贝（调用方修改不影响注册表）。

        Raises:
            无。

        Side Effects:
            无。

        Example:
            无（见 register 的 Example）。
        """
        return list(self._tools.keys())
