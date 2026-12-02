"""multiagent 顶图装配（规格 §8.10.3）：diagnose → supervisor ⇄ 三个角色子图。

架构位置：本模块是 core/agents/ 包的门面，上游是 core/runner.py（按
mode=multiagent 时调 build_multi_graph），下游是 supervisor.py、subagent.py
与 core/nodes.py 的 diagnose/finalize。

依赖边界：允许依赖本包内模块与 core/nodes.py；禁止依赖 cli/、store/ 具体
实现（均经 deps 注入）。

关键概念：
    - 「顶图」：START → diagnose → supervisor；supervisor 条件边分流到
      locator/repairer/critic 三个包装节点或 finalize；三个角色节点执行完
      都固定回到 supervisor（下属之间不直接通信，§4.3 第 1 条）。
    - 「包装节点」：三个角色节点是 subagent.make_role_node 产出的函数——
      构造内层状态、驱动子图、映射回父状态（§8.10.5 显式映射）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langgraph.graph import END, START, StateGraph

from codefix.core.agents.subagent import build_agent_subgraph, make_role_node
from codefix.core.agents.supervisor import make_supervisor_node, route_after_supervisor
from codefix.core.nodes import (
    NODE_CRITIC,
    NODE_DIAGNOSE,
    NODE_FINALIZE,
    NODE_LOCATOR,
    NODE_REPAIRER,
    NODE_SUPERVISOR,
    make_diagnose_node,
    make_finalize_node,
)
from codefix.core.state import AgentState

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from codefix.core.nodes import GraphDeps


def build_multi_graph(
    deps: GraphDeps, checkpointer: Any = None
) -> StateGraph:
    """装配 multiagent 顶图（规格 §8.10.3）。

    Args:
        deps: 父图依赖；registry 供 diagnose 的初诊测试用，角色子图内部
            会各自换成角色工具视图。
        checkpointer: 父图 Checkpointer；三个角色子图必须挂同一个（子图内
            interrupt 挂起恢复的前提，§8.9），因此在这里一并传给子图编译。

    Returns:
        未编译的顶层 StateGraph（runner 再统一 compile 挂父 Checkpointer）。
    """
    graph = StateGraph(AgentState)
    graph.add_node(NODE_DIAGNOSE, make_diagnose_node(deps))
    graph.add_node(NODE_SUPERVISOR, make_supervisor_node(deps))
    graph.add_node(NODE_FINALIZE, make_finalize_node(deps))

    # 三个角色：各自编译子图（挂同一 Checkpointer）并包装成顶图节点
    for role, node_name in (
        ("locator", NODE_LOCATOR),
        ("repairer", NODE_REPAIRER),
        ("critic", NODE_CRITIC),
    ):
        subgraph: CompiledStateGraph = build_agent_subgraph(deps, role, checkpointer=checkpointer)
        graph.add_node(node_name, make_role_node(deps, role, subgraph))

    # 顶图边：诊断 → 主管；主管条件分流；三角色执行完固定回主管
    graph.add_edge(START, NODE_DIAGNOSE)
    graph.add_edge(NODE_DIAGNOSE, NODE_SUPERVISOR)
    graph.add_conditional_edges(
        NODE_SUPERVISOR,
        route_after_supervisor(deps),
        {
            NODE_LOCATOR: NODE_LOCATOR,
            NODE_REPAIRER: NODE_REPAIRER,
            NODE_CRITIC: NODE_CRITIC,
            NODE_FINALIZE: NODE_FINALIZE,
        },
    )
    graph.add_edge(NODE_LOCATOR, NODE_SUPERVISOR)
    graph.add_edge(NODE_REPAIRER, NODE_SUPERVISOR)
    graph.add_edge(NODE_CRITIC, NODE_SUPERVISOR)
    graph.add_edge(NODE_FINALIZE, END)
    return graph
