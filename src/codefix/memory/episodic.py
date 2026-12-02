"""EpisodicMemory：跨 Run 的情节记忆（SQLite，结构化 SQL 匹配，严禁向量）。

架构位置：本模块属于 memory/ 记忆层。**不接入主流程**（规格 §8.5 实现说明：
接入必须先修订规格写明注入点与检索时机——避免「写了没用上」的模块歧义）；
当前上游只有测试与离线查询工具，下游是独立 SQLite 文件。自建 episodes 表，
不依赖 store/（与 RunStore 的 schema/事务互不干扰）。

依赖边界：仅依赖标准库（sqlite3 / datetime / pathlib / re / typing）；
禁止依赖 store/（自建表契约）与任何向量检索 / embedding 库（规格 §1.3
无 RAG 红线——「相似检索」只允许 SQL 关键词结构匹配）。

关键概念：
    - 「情节记忆」：把每次 Run 的结局（描述/命令/状态/步数/摘要）存进
      episodes 表，供以后同类任务开工前参考——类比人的「上次这种错我是
      怎么修的」。它存的是**Run 级**经验，与存代码上下文的 context/ 层无关。
    - 「结构化匹配 vs 向量检索」：similar_past_runs 把任务描述分词后用
      SQL LIKE 做 OR 子串匹配——纯字符串结构操作，可解释、零依赖；向量
      检索要算 embedding 相似度，是规格明令禁止的路线，二者有本质区别。
"""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# episodes 建表语句（交付契约规定的列结构，与规格 §8.5 对齐）。
# success 用 INTEGER(0/1) 存布尔：SQLite 无原生 BOOL 类型。
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
  run_id TEXT PRIMARY KEY,
  task_desc TEXT,
  test_command TEXT,
  status TEXT,
  success INTEGER,
  steps INTEGER,
  summary TEXT,
  created_at TEXT
)
"""


class EpisodicMemory:
    """跨 Run 情节记忆的 SQLite 存取器（独立可用，不接主流程）。

    关键属性：
        _conn: sqlite3 连接（构造时打开，close() 关闭）；库文件由 db_path
            指定，表不存在则现场自建。

    生命周期：由调用方（离线查询工具/测试）构造；用完应调 close() 释放
    连接（不调也只泄漏一个句柄，进程退出自动回收）。

    并发与可变状态：构造时以 check_same_thread=False 打开（LangGraph 节点
    可能运行于非创建线程），但本类**无内部锁**——调用方需保证同一时刻只有
    一个线程读写；每个 add_run 即时 commit，无长事务。
    """

    def __init__(self, db_path: str) -> None:
        """打开（必要时创建）SQLite 库并建 episodes 表。

        Args:
            db_path: SQLite 库文件路径（相对路径按进程工作目录解析）；
                特殊值 ":memory:" 为 sqlite3 内存库（测试用），父目录处理
                被跳过。

        Returns:
            无（构造器）。

        Raises:
            sqlite3.Error: 路径非法或库文件损坏时向上透传（调用方决定兜底）。

        Side Effects:
            父目录不存在时创建目录；库中无 episodes 表时建表（幂等，已有表
            不重建不清数据）。

        Example:
            >>> mem = EpisodicMemory(":memory:")
            >>> mem.close()
        """
        # ":memory:" 是 sqlite3 的特殊连接串（内存库），不能当文件路径处理
        if db_path != ":memory:":
            p = Path(db_path)
            # 父目录缺失时 sqlite3 会直接报错：先建目录让调用方零负担
            if not p.parent.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False：允许跨线程使用（LangGraph 语境），并发
        # 安全责任上移给调用方（见类 docstring）
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        # 建表幂等：CREATE IF NOT EXISTS 保证重复构造不报错、不清数据
        self._conn.execute(_CREATE_TABLE_SQL)
        self._conn.commit()

    def add_run(
        self,
        run_id: str,
        desc: str,
        cmd: str,
        status: str,
        success: bool,
        steps: int,
        summary: str,
    ) -> None:
        """归档一次 Run 的结局到 episodes 表。

        Args:
            run_id: Run 唯一 id（同 LangGraph thread_id）。
            desc: 任务描述（来自 Task.description）。
            cmd: 测试命令（来自 Task.test_command）。
            status: Run 终态（RunStatus 字符串值，如 "DONE"/"FAILED"）。
            success: 测试是否通过（bool；入库存为 0/1 整数）。
            steps: 总步数，单位：步。
            summary: 收尾摘要文本（来自 final_output 或蒸馏结论）。

        Returns:
            无。

        Raises:
            sqlite3.Error: 写入失败向上透传（库被锁/磁盘满等）。

        Side Effects:
            写 episodes 表并即时 commit；同 run_id 重复归档时**覆盖**旧行
            （INSERT OR REPLACE，幂等重放安全）。

        Example:
            >>> mem = EpisodicMemory(":memory:")
            >>> mem.add_run("run-x", "修复 add() 运算符错误", "python -m pytest",
            ...             "DONE", True, 5, "改 calc.py 一行")
            >>> mem.close()
        """
        # UTC ISO 时间戳：跨时区可比较，字符串排序即时间排序
        now = datetime.now(UTC).isoformat()
        # INSERT OR REPLACE：同一 run_id 重复归档以最新结果覆盖（幂等）
        self._conn.execute(
            "INSERT OR REPLACE INTO episodes "
            "(run_id, task_desc, test_command, status, success, steps, summary, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, desc, cmd, status, int(success), steps, summary, now),
        )
        # 即时 commit：不攒长事务——本类的调用节奏是「一次归档一提交」
        self._conn.commit()

    def similar_past_runs(self, desc: str, limit: int = 3) -> list[dict[str, Any]]:
        """按任务描述关键词检索历史 Run（结构化 SQL LIKE，严禁向量检索）。

        匹配规则：把 desc 分词（Unicode 单词字符 `\\w` 语义——英文单词与中文连续段各成
        一词），过滤 <2 字符碎片，对 task_desc 做 OR 的 LIKE 子串匹配；命中
        按创建时间倒序（最新经验优先）。**这是纯 SQL 字符串结构匹配**——
        任何 embedding / 余弦相似度都违反规格 §1.3 红线，不得引入。

        Args:
            desc: 当前任务描述文本；从中提取关键词。
            limit: 返回条数上限，单位：条；默认 3（规格示例值）。传 0 或负数
                返回空列表。

        Returns:
            命中行的 dict 列表（键 = episodes 表列名；success 已还原为 bool），
            按创建时间倒序；无关键词命中或无有效关键词时返回**最近的
            limit 条**（保底可参考样本，而不是空手）。

        Raises:
            无。检索异常不抛（本方法属于「锦上添花」的参考路线）。

        Side Effects:
            无（只读查询；不建索引——表规模是 Run 级，全表 LIKE 足够快）。

        Example:
            >>> mem = EpisodicMemory(":memory:")
            >>> mem.add_run("run-1", "修复 add 函数", "pytest", "DONE", True, 5, "ok")
            >>> mem.similar_past_runs("add 函数")[0]["run_id"]
            'run-1'
        """
        # limit 归一：0/负数直接空结果，免得 SQL LIMIT 收到负数报错
        if limit <= 0:
            return []
        # 分词：非「单词字符」一律当分隔符（re 的 \w 对 Unicode 生效，中文连
        # 续段保留为整词）；小写化做大小写不敏感匹配；<2 字符碎片信息量太低
        words = [w.lower() for w in re.split(r"[^\w]+", desc) if len(w) >= 2]
        clauses: list[str] = []
        params: list[str] = []
        for w in words:
            # LIKE 通配符转义（\ % _）：关键词来自用户文本，含通配符会误伤匹配；
            # 反斜杠最先转义，防止转义符自身被二次解释
            esc = w.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            # OR 连接召回宽松：宁可多给几条参考让人工/LLM 筛，也不漏掉真同类
            clauses.append("task_desc LIKE ? ESCAPE '\\'")
            params.append(f"%{esc}%")
        # 无有效关键词时退化为「最近 limit 条」：调用方总能拿到可参考样本
        where = " OR ".join(clauses) if clauses else "1=1"
        # rowid 作次序兜底：同秒创建的多条也能有稳定先后
        sql = (
            "SELECT run_id, task_desc, test_command, status, success, steps, "
            f"summary, created_at FROM episodes WHERE {where} "
            "ORDER BY created_at DESC, rowid DESC LIMIT ?"
        )
        try:
            rows = self._conn.execute(sql, [*params, limit]).fetchall()
        except sqlite3.Error:
            # 检索是参考性路线：库异常时返回空列表，不打断调用方主流程
            return []
        out: list[dict[str, Any]] = []
        for row in rows:
            # success 列存的是 0/1 整数，出参还原为 bool——调用方不感知存储编码
            out.append(
                {
                    "run_id": row[0],
                    "task_desc": row[1],
                    "test_command": row[2],
                    "status": row[3],
                    "success": bool(row[4]),
                    "steps": row[5],
                    "summary": row[6],
                    "created_at": row[7],
                }
            )
        return out

    def close(self) -> None:
        """关闭底层 SQLite 连接（幂等：重复调用安全）。

        Args:
            无。

        Returns:
            无。

        Raises:
            无。关闭阶段的异常一律吞掉（收尾路径不值得抛错）。

        Side Effects:
            释放数据库连接；关闭后再用会由 sqlite3 抛 ProgrammingError
            （属调用方误用，不在本类兜底范围）。

        Example:
            >>> mem = EpisodicMemory(":memory:")
            >>> mem.close()
            >>> mem.close()  # 幂等
        """
        try:
            self._conn.close()
        except sqlite3.Error:
            # 连接已坏/已关：关闭路径吞掉异常，收尾不受影响
            pass
