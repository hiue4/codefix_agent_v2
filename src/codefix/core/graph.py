"""单 Agent 模式图装配（react / plan_execute，规格 §4.2 / §8.6）。

架构位置：本模块位于编排层，上游是 core/runner.py（build → compile → invoke），
下游是 core/nodes.py 的节点工厂与路由函数。multiagent 顶图在
core/agents/__init__.py 单独装配，本模块不感知。

依赖边界：允许依赖 core/nodes.py（节点与 GraphDeps）、core/state.py（状态
schema）与 langgraph；禁止依赖 llm/tools/store 的具体实现（都经 deps 注入）。

关键概念：
    - 「StateGraph」：LangGraph 的状态机构建器——add_node 绑定节点函数、
      add_edge 连固定边、add_conditional_edges 连按路由函数分流的边；
      compile() 之后得到可 invoke 的 CompiledStateGraph。
    - 「模式决定图形态」：react 模式不装配 plan 节点（诊断后直接 decide，
      反思后也回 decide）；plan_execute 装配全图（含 reflect → plan 重规划
      回边）。两种模式共享其余全部节点。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langgraph.graph import END, START, StateGraph

from codefix.core.nodes import (
    NODE_APPROVAL,
    NODE_DECIDE,
    NODE_DIAGNOSE,
    NODE_EXECUTE,
    NODE_FINALIZE,
    NODE_GUARD,
    NODE_PLAN,
    NODE_RECORD,
    NODE_REFLECT,
    make_approval_node,
    make_decide_node,
    make_diagnose_node,
    make_execute_node,
    make_finalize_node,
    make_guard_node,
    make_plan_node,
    make_record_node,
    make_reflect_node,
    route_after_approval,
    route_after_decide,
    route_after_diagnose,
    route_after_guard,
    route_after_record,
    route_after_reflect,
)
from codefix.core.state import AgentState

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph

    from codefix.core.nodes import GraphDeps


def build_graph(deps: GraphDeps) -> StateGraph:
    """按模式装配单 Agent 图（规格 §4.2 数据流）。

    Args:
        deps: 由 AgentRunner.create 组装的图依赖；deps.mode 决定是否装配
            plan 节点（react 跳过、plan_execute 全图）。

    Returns:
        未编译的 StateGraph；同一批节点函数被三种模式共享。
        schema 用 AgentState（TypedDict）：langgraph 读取其中
        Annotated[list, add] 注解为 messages/steps/reports/patches 装配
        「追加合并」归约器，其余字段为「后写覆盖」。
    """
    graph = StateGraph(AgentState)
    graph.add_node(NODE_DIAGNOSE, make_diagnose_node(deps))
    graph.add_node(NODE_DECIDE, make_decide_node(deps))
    graph.add_node(NODE_GUARD, make_guard_node(deps))
    graph.add_node(NODE_APPROVAL, make_approval_node(deps))
    graph.add_node(NODE_EXECUTE, make_execute_node(deps))
    graph.add_node(NODE_RECORD, make_record_node(deps))
    graph.add_node(NODE_REFLECT, make_reflect_node(deps))
    graph.add_node(NODE_FINALIZE, make_finalize_node(deps))

    # 边 1：START → diagnose；diagnose 后按模式分流（react 无 plan 直达 decide）
    graph.add_edge(START, NODE_DIAGNOSE)
    graph.add_conditional_edges(
        NODE_DIAGNOSE,
        route_after_diagnose,
        {NODE_PLAN: NODE_PLAN, NODE_DECIDE: NODE_DECIDE} if _has_plan(deps)
        else {NODE_DECIDE: NODE_DECIDE},
    )
    if _has_plan(deps):
        graph.add_node(NODE_PLAN, make_plan_node(deps))
        graph.add_edge(NODE_PLAN, NODE_DECIDE)

    # 边 2/3/4/5：决策 → 审查 → 审批/执行 → 落库
    graph.add_conditional_edges(
        NODE_DECIDE,
        route_after_decide,
        {NODE_GUARD: NODE_GUARD, NODE_REFLECT: NODE_REFLECT},
    )
    graph.add_conditional_edges(
        NODE_GUARD,
        route_after_guard,
        {NODE_APPROVAL: NODE_APPROVAL, NODE_EXECUTE: NODE_EXECUTE, NODE_RECORD: NODE_RECORD},
    )
    graph.add_conditional_edges(
        NODE_APPROVAL,
        route_after_approval,
        {NODE_EXECUTE: NODE_EXECUTE, NODE_RECORD: NODE_RECORD},
    )
    graph.add_edge(NODE_EXECUTE, NODE_RECORD)

    # 边 6：落库后按「完成/测试通过/pending 队列」分流
    graph.add_conditional_edges(
        NODE_RECORD,
        route_after_record,
        {
            NODE_FINALIZE: NODE_FINALIZE,
            NODE_REFLECT: NODE_REFLECT,
            # pending 队列非空 → 回 decide 出队执行（多工具调用的成组意图）
            NODE_DECIDE: NODE_DECIDE,
        },
    )

    # 边 7：反思后按预算/重规划分流；react 模式的重规划直接回 decide
    if _has_plan(deps):
        graph.add_conditional_edges(
            NODE_REFLECT,
            route_after_reflect(deps),
            {NODE_PLAN: NODE_PLAN, NODE_DECIDE: NODE_DECIDE, NODE_FINALIZE: NODE_FINALIZE},
        )
    else:
        graph.add_conditional_edges(
            NODE_REFLECT,
            route_after_reflect(deps),
            {NODE_PLAN: NODE_DECIDE, NODE_DECIDE: NODE_DECIDE, NODE_FINALIZE: NODE_FINALIZE},
        )

    graph.add_edge(NODE_FINALIZE, END)
    return graph


def _has_plan(deps: GraphDeps) -> bool:
    """判断当前模式是否装配 plan 节点（react=False，plan_execute=True）。

    Args:
        deps: 图依赖（读 mode）。

    Returns:
        mode == plan_execute 时 True——react 模式跳过规划、反思后也回 decide。
    """
    return deps.mode == "plan_execute"


def compile_graph(
    deps: GraphDeps, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    """装配并编译图（可选挂 Checkpointer）。

    Args:
        deps: 图依赖。
        checkpointer: 持久化器；非 None 时 approval 节点走 interrupt 挂起
            恢复路径（thread_id = run_id，规格 §8.11）。

    Returns:
        可 invoke/stream 的 CompiledStateGraph。
    """
    graph = build_graph(deps)
    return graph.compile(checkpointer=checkpointer)
