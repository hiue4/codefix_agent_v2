"""Checkpointer 装配工厂：按配置装配 LangGraph 的状态持久化器（规格 §8.11）。

架构位置：本模块属于存储层（store/），上游是 core/runner.py 的
AgentRunner.create（读 settings.graph.checkpointer 决定装配哪种）；下游是
langgraph 的 checkpointer 实现包（langgraph-checkpoint-sqlite / langgraph
内置 memory saver）。RunStore 与 SqliteSaver 共用同一 SQLite 文件
（settings.db_path()，规格 §8.11），thread_id = run_id。

依赖边界：允许依赖标准库（pathlib）与 langgraph 的 checkpointer 模块；
禁止依赖 core/ 其它节点实现与任何业务模块（本模块只是装配工厂）；
langgraph-checkpoint-sqlite 属可选安装包，因此其 import 必须延迟到函数内。

关键概念：
    - 「Checkpointer」：LangGraph 的状态持久化层。每个超步（superstep）
      结束后把全图状态快照存档；配合 interrupt() 挂起原语，才能在人工
      审批后用 Command(resume=...) 从同一位置继续执行（规格 §8.6 / §8.9）。
      没有它，进程退出即丢图状态，interrupt 不可用。
    - 「thread_id = run_id」：LangGraph 按 thread_id 区分不同执行流的
      状态快照；本项目把 run_id 兼作 thread_id，一次 Run 的全部挂起/
      恢复都落在同一线程档案上（含子图内 interrupt，规格 §8.9）。
    - 「上下文管理器语义」：SqliteSaver.from_conn_string 是 @contextmanager
      工厂——直接调用拿到的是上下文管理器对象而非 saver 实例，必须进入
      with 才能得到真 saver；本工厂立即 __enter__() 取出实例返回，详见
      build_checkpointer 的 docstring。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# msgpack 反序列化白名单：core/types.py 的全部跨模块数据类。
# 每项是 (模块路径, 类型名) 二元组，供 JsonPlusSerializer 的
# allowed_msgpack_modules 参数使用（见 build_checkpointer 的 sqlite 分支）。
_ALLOWED_MSGPACK_TYPES: list[tuple[str, ...]] = [
    ("codefix.core.types", name)
    for name in (
        "Task", "ContextBundle", "Message", "Step", "ToolCall", "Plan",
        "Reflection", "Usage", "GuardAction", "GuardDecision",
        "ApprovalRequest", "AgentReport", "RunResult", "ChatResponse",
    )
]


def build_checkpointer(kind: str, db_path: str | Path | None = None) -> Any:
    """按 kind 装配并返回一个可用的 LangGraph Checkpointer。

    装配映射（规格 §8.11）：
        - "sqlite"：SqliteSaver（langgraph.checkpoint.sqlite，来自
          langgraph-checkpoint-sqlite 包），持久化到与 RunStore 同一个
          SQLite 文件；
        - "memory"：InMemorySaver（langgraph 内置），进程内存态，测试用；
        - "none"：返回 None（关闭持久化，interrupt 不可用，纯单轮流）。

    Args:
        kind: 装配类型（settings.graph.checkpointer，CheckpointerKind 值
            之一：sqlite | memory | none）。
        db_path: SQLite 文件路径（settings.db_path()），仅 kind="sqlite"
            需要；父目录不存在时会自动创建。

    Returns:
        对应的 checkpointer 实例；kind="none" 时返回 None。返回类型标 Any
        而非具体类，是为了不把可选包 langgraph-checkpoint-sqlite 提升为
        本模块的 import 期硬依赖。

    Raises:
        ValueError: kind="sqlite" 但未给 db_path；或 kind 不在三种取值内
            （配置错误应尽早暴露，不能静默降级成别的持久化语义）。
        ImportError: kind="sqlite" 且未安装 langgraph-checkpoint-sqlite
            （提示安装命令，而不是抛一个模糊的 ModuleNotFoundError）。
        sqlite3.Error: 打开数据库失败（路径不可写等，由 SqliteSaver 内部
            的 sqlite3.connect 抛出，本函数不吞）。

    Side Effects:
        kind="sqlite" 时：创建 db_path 的父目录、打开一个 SQLite 连接
        （由返回的 saver 持有，进程存续期间保持打开；见下方说明）。

    Example:
        >>> saver = build_checkpointer("memory")   # doctest: +SKIP
        >>> graph = compile_graph(deps, checkpointer=saver)  # doctest: +SKIP
    """
    # ── sqlite：持久化到与 RunStore 共用的同一个 DB 文件 ──────────────
    if kind == "sqlite":
        # db_path 缺失属于装配错误：宁可显式报错也不猜一个临时路径，
        # 否则 checkpointer 与 RunStore 会各写各的库，thread_id 对不上
        if db_path is None:
            raise ValueError('build_checkpointer(kind="sqlite") 需要 db_path')
        # 父目录先建：sqlite3.connect 不自建目录（与 RunStore 同一约定）
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver
        except ImportError as exc:
            # 不吞：sqlite checkpointer 是显式配置的持久化语义，缺包必须
            # 让使用者看到可操作的安装提示，静默换成 memory 会造成
            # 「以为在持久化其实重启即丢」的隐性事故
            raise ImportError(
                "kind='sqlite' 需要 langgraph-checkpoint-sqlite 包："
                "pip install langgraph-checkpoint-sqlite"
            ) from exc
        # serde 注册本项目数据类：langgraph 的 msgpack 序列化默认不认识
        # codefix.core.types 的 dataclass，每次恢复快照都打「Deserializing
        # unregistered type」告警，且未来严格模式会直接拒绝反序列化。
        # 显式注册后：告警消失、挂起恢复对全部状态类型稳定可用。
        import sqlite3

        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        serde = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_TYPES)
        # 直接持有连接构造（不再走 from_conn_string 的上下文管理器语义）：
        # 连接随返回的 saver 存活到进程结束，与 RunStore 常驻连接同款
        # 生命周期；WAL 已保证崩溃不丢已提交数据。
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        return SqliteSaver(conn, serde=serde)

    # ── memory：进程内内存态，测试与一次性运行 ───────────────────────
    if kind == "memory":
        # 延迟 import：不把 langgraph 提升为本模块 import 期依赖之外，
        # 还能避免 kind="none" 的最小环境也必须装好 langgraph
        from langgraph.checkpoint.memory import InMemorySaver

        # InMemorySaver 无参数构造：快照存进程内存，重启即丢（语义如名）
        return InMemorySaver()

    # ── none：显式关闭持久化 ─────────────────────────────────────────
    if kind == "none":
        # 返回 None 而非哨兵对象：compile_graph(checkpointer=None) 是
        # LangGraph 认可的「无持久化」写法，调用方无需特判
        return None

    # 未知 kind：settings 层已校验枚举，走到这里说明绕过了配置层，
    # 显式报错防呆
    raise ValueError(f"build_checkpointer: 未知 kind={kind!r}（允许 sqlite|memory|none）")
