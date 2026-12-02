"""RunStore：把 Run / Step / 补丁 / 审批四类业务事实落入 SQLite（规格 §8.11）。

架构位置：本模块属于存储层（store/），上游是 core/runner.py（create_run /
append_step / finish_run 写路径）、hitl/approval.py（approvals 表读写，见
规格 §8.9「审批结果必须落库」）、cli/main.py 与 dashboard/app.py（list_runs /
get_* 只读路径）；下游只有 SQLite 数据库文件（settings.store.db_path，默认
./data/runs.db，规格 §9 store 配置节）。事件流 JSONL 由同包 trace_store.py
负责，本模块除建库外不碰文件系统。

依赖边界：允许依赖标准库（sqlite3 / threading / json / datetime / pathlib）
与 core/types.py 数据模型；禁止依赖 llm/、tools/、context/、observability/
等其它业务模块（存储层必须处于依赖链最底层，避免反向耦合）。

关键概念：
    - 「WAL 模式」：SQLite 的 Write-Ahead Logging 日志模式（PRAGMA
      journal_mode=WAL）。写操作先追加到 -wal 文件、检查点时再合并回主库；
      读写互不阻塞、崩溃后自动恢复，适合「Agent 边跑边落库 + CLI/Dashboard
      同时读」的并发场景（规格 §8.11 明确要求开 WAL）。
    - 「单连接 + 全局锁」：sqlite3 默认禁止跨线程复用同一连接，本类以
      check_same_thread=False 放开限制，代价是所有访问必须串行——统一用
      threading.Lock 包住每一次读写，防止 LangGraph 回调线程与主线程同时
      操作连接导致「database is locked」或数据交错。
    - 「幂等写」：steps / approvals 用 INSERT OR REPLACE——LangGraph 从
      Checkpointer 恢复后可能对同一 (run_id, idx) 二次落库，覆盖写保证不撞
      主键崩溃，最终状态以最后一次写入为准。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from codefix.core.types import ApprovalRequest, RunResult, Step, Task, new_id

# 内嵌兜底建表 SQL：与同目录 schema.sql 逐字一致。
# 为什么要兜底：包以 zip/单文件方式分发或 schema.sql 漏打包时，RunStore
# 仍能自建库表，而不是在首次建库时崩溃（规格 §14 降级原则）。
_FALLBACK_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, repo TEXT, task TEXT, mode TEXT,
  status TEXT, success INTEGER, steps INTEGER,
  prompt_tokens INTEGER, completion_tokens INTEGER, cost_usd REAL,
  duration_ms INTEGER, result TEXT,
  created_at TEXT, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS steps (
  run_id TEXT, idx INTEGER, state TEXT, agent TEXT DEFAULT '',
  thought TEXT, tool TEXT, args TEXT, observation TEXT, ok INTEGER,
  elapsed_ms INTEGER, tokens INTEGER, created_at TEXT,
  PRIMARY KEY (run_id, idx)
);
CREATE TABLE IF NOT EXISTS patches (
  run_id TEXT, idx INTEGER, file TEXT, diff TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS approvals (
  run_id TEXT, idx INTEGER, tool TEXT, args TEXT,
  status TEXT, decided_by TEXT, created_at TEXT, decided_at TEXT,
  PRIMARY KEY (run_id, idx)
);
CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs (created_at);
CREATE INDEX IF NOT EXISTS idx_patches_run ON patches (run_id, idx);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals (status);
"""

# 存储层中间态：Run 已创建但尚未结算（RunStatus 枚举只定义终态，
# 所以这里用字符串常量，CLI 列表可据此显示「进行中」）。
_STATUS_RUNNING = "RUNNING"

# 审批单初始状态（ApprovalStatus.PENDING 的字符串值；避免 import 整个枚举，
# 存储层只落字符串）。
_STATUS_PENDING = "PENDING"


def _now_iso() -> str:
    """生成当前时刻的 ISO 8601 带时区时间戳。

    全模块所有 created_at / finished_at / decided_at 统一经由本函数生成，
    保证落库时间戳格式一致（规格 §8.11 实现要点：ISO 8601 带时区），
    且字典序与时间序一致，便于 SQL 按 created_at 排序。

    Args:
        无参数（时间戳取自系统当前时刻 datetime.now()）。

    Returns:
        形如 "2026-12-02T07:41:04.123456+08:00" 的字符串；带本地时区
        偏移，跨时区部署也能还原绝对时刻。
    """
    return datetime.now().astimezone().isoformat()


def _dumps(value: object) -> str:
    """把任意对象序列化为 UTF-8 友好的 JSON 字符串。

    Args:
        value: 待序列化对象（通常是 dict / list）。

    Returns:
        JSON 文本；ensure_ascii=False 保留中文可读性（steps.args、
        runs.result、approvals.args 落库统一走本函数）。
    """
    return json.dumps(value, ensure_ascii=False, default=str)


def _loads(text: str, default: object) -> object:
    """把落库的 JSON 文本解析回对象，坏数据时返回默认值。

    Args:
        text: 数据库里的 JSON 字符串（可能为 NULL 转成的 "" 或历史脏数据）。
        default: 解析失败时的返回值（调用方各自传入空 dict / 空列表）。

    Returns:
        解析结果；text 为空或非法 JSON 时返回 default。
    """
    # 空串/NULL 直接走默认值：老版本数据或未结算字段允许为空
    if not text:
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 吞掉：读路径遇到历史脏数据不应让 CLI/Dashboard 整页崩溃，
        # 降级为默认值即可（写路径永远走 _dumps，新数据不会坏）。
        return default


class RunStore:
    """基于 SQLite 的 Run 持久化仓库（runs / steps / patches / approvals 四张表）。

    关键属性：
        _db_path: 数据库文件路径（str(db_path) 后的字符串形式）。
        _conn: 进程内唯一的 sqlite3 连接（check_same_thread=False，
            所有访问都套在 _lock 里串行执行）。
        _lock: threading.Lock，跨线程共享连接的串行化保护。
        _closed: 连接是否已关闭（close() 后防误用）。

    生命周期：由 AgentRunner / CLI 在进程启动时创建一次、进程退出前调用
    close()；实例可复用于任意多个 Run；close() 后实例不可再用。

    并发与可变状态：多线程安全（全部方法持 _lock）；不做进程间并发写
    保护——多进程同写依赖 WAL 的「最后一个写者赢」语义，本项目单进程运行
    （Dashboard 只读 + 审批写回，冲突面极小）。
    """

    def __init__(self, db_path: str | Path) -> None:
        """建库、开 WAL、按 schema.sql 建表。

        Args:
            db_path: 数据库文件路径（来自 settings.db_path()，相对路径
                由调用方先解析为绝对路径更佳；父目录不存在时本方法会创建）。

        Returns:
            无（构造器）。

        Raises:
            sqlite3.Error: 建库或建表失败（磁盘不可写、SQL 损坏等）。

        Side Effects:
            创建父目录与数据库文件；对连接执行 PRAGMA journal_mode=WAL；
            executescript 建四张表与索引（IF NOT EXISTS，幂等可重复执行）。
        """
        self._db_path = str(db_path)
        # 父目录必须先建：sqlite3.connect 不会自建目录，缺目录会报
        # "unable to open database file"
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        # 行转 dict 的工厂：让读方法直接拿到字段名访问，杜绝按位置取列
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._closed = False
        with self._lock:
            # 开 WAL（规格 §8.11）：读写不互斥，CLI 读列表不阻塞 Agent 落库
            self._conn.execute("PRAGMA journal_mode=WAL")
            # 优先读同目录 schema.sql（单一事实来源，含列注释与索引）
            schema_path = Path(__file__).parent / "schema.sql"
            try:
                schema_sql = schema_path.read_text(encoding="utf-8")
            except OSError:
                # 兜底：schema.sql 缺失/不可读时用内嵌同文 SQL（见模块头注释）
                schema_sql = _FALLBACK_SCHEMA_SQL
            # executescript 一次跑完整脚本；所有语句均 IF NOT EXISTS，
            # 对已有库重复执行不会破坏数据
            self._conn.executescript(schema_sql)
            self._conn.commit()

    # ───────────────────────────── 写路径 ─────────────────────────────

    def create_run(self, task: Task, mode: str) -> str:
        """创建一条 Run 头记录并返回新 run_id。

        由 AgentRunner.run 在 invoke 图之前调用；run_id 同时作为 LangGraph
        的 thread_id（规格 §8.11），是后续所有 steps / patches / approvals /
        事件流文件的关联键。

        Args:
            task: 待修复任务（repo 落 repo 列，其余字段 JSON 落 task 列）。
            mode: 运行模式字符串（react | plan_execute | multiagent）。

        Returns:
            新生成的 run_id，形如 "run-1a2b3c4d5e6f"（new_id("run-")）。

        Raises:
            sqlite3.Error: 插入失败（磁盘满等）。

        Side Effects:
            向 runs 表插入一行（status="RUNNING"、finished_at=NULL）。
        """
        run_id = new_id("run-")
        # task 列存完整 Task 的 JSON：repo 单独冗余一列是为了 list 页面
        # 不必解析 JSON 就能显示仓库路径
        task_json = _dumps(
            {
                "repo_path": task.repo_path,
                "test_command": task.test_command,
                "description": task.description,
                "task_id": task.task_id,
            }
        )
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs (run_id, repo, task, mode, status, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, task.repo_path, task_json, mode, _STATUS_RUNNING, _now_iso()),
            )
            self._conn.commit()
        return run_id

    def append_step(self, run_id: str, step: Step) -> None:
        """把一步轨迹写入 steps 表。

        record 节点每完成一步调用一次；本方法只写 steps 表（人读摘要），
        对应的 tool_result 事件由调用方另行经 TraceStore.emit 写入事件流
        （两个存储职责分离，规格 §8.11：steps 表 = 人读摘要行，
        .events.jsonl = 回放源）。

        Args:
            run_id: 所属 Run（create_run 的返回值）。
            step: 轨迹步；step.idx 是 Run 内单调步号，(run_id, idx) 联合主键。

        Returns:
            无（仅把一步轨迹落库；调用方 record 节点不消费返回值）。

        Raises:
            sqlite3.Error: 写入失败。

        Side Effects:
            向 steps 表插入或覆盖一行（INSERT OR REPLACE：从 Checkpointer
            恢复重放同一 (run_id, idx) 时不撞主键，最终以最后一次为准）。
        """
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO steps"
                " (run_id, idx, state, agent, thought, tool, args, observation,"
                "  ok, elapsed_ms, tokens, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    step.idx,
                    step.state,
                    step.agent,
                    step.thought,
                    step.tool,
                    _dumps(step.args),
                    step.observation,
                    # SQLite 无布尔类型：True→1 / False→0
                    int(step.ok),
                    step.elapsed_ms,
                    step.tokens,
                    _now_iso(),
                ),
            )
            self._conn.commit()

    def save_patch(self, run_id: str, idx: int, file: str, diff: str) -> None:
        """把一个补丁存档到 patches 表。

        execute 节点每次 apply_patch / write_file 成功后调用；同一 Run 允许
        多行、甚至同一文件多行（迭代修复），所以本表无主键。

        Args:
            run_id: 所属 Run。
            idx: 触发该补丁的步号（与 steps 表 idx 对齐，供溯源）。
            file: 被修改文件的仓库相对路径。
            diff: unified diff 文本（Dashboard Diff 页直接渲染）。

        Returns:
            无（仅存档补丁行；Diff 页 / runs show 事后读取）。

        Raises:
            sqlite3.Error: 写入失败。

        Side Effects:
            向 patches 表插入一行。
        """
        with self._lock:
            self._conn.execute(
                "INSERT INTO patches (run_id, idx, file, diff, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (run_id, idx, file, diff, _now_iso()),
            )
            self._conn.commit()

    def finish_run(self, run_id: str, result: RunResult) -> None:
        """用 RunResult 结算一条 Run（finalize 节点的落库出口）。

        既更新 runs 表的标量列（供列表页快速筛选排序），又把完整
        RunResult.to_dict() 存进 result 列（供 runs show 展示补丁与分角色
        账单），两层信息冗余但各有消费方。

        Args:
            run_id: 所属 Run。
            result: 结算结果；status 应为 RunStatus 之一（DONE / FAILED /
                TIMEOUT / BUDGET_EXCEEDED）。

        Returns:
            无（仅结算 runs 表对应行；run_id 不存在时以 KeyError 显式失败）。

        Raises:
            KeyError: run_id 不存在（调用方传错 id，宁可早炸不可静默丢结算）。
            sqlite3.Error: 更新失败。

        Side Effects:
            更新 runs 表对应行的 status / success / 汇总用量 / result /
            finished_at。
        """
        with self._lock:
            cur = self._conn.execute(
                "UPDATE runs SET status=?, success=?, steps=?, prompt_tokens=?,"
                " completion_tokens=?, cost_usd=?, duration_ms=?, result=?,"
                " finished_at=? WHERE run_id=?",
                (
                    result.status,
                    int(result.success),
                    result.steps,
                    result.prompt_tokens,
                    result.completion_tokens,
                    result.cost_usd,
                    result.duration_ms,
                    _dumps(result.to_dict()),
                    _now_iso(),
                    run_id,
                ),
            )
            self._conn.commit()
        # rowcount 为 0 说明 run_id 根本不存在：这是调用方 bug，
        # 抛 KeyError 让上层在开发期就发现
        if cur.rowcount == 0:
            raise KeyError(f"finish_run: run_id 不存在: {run_id}")

    # ───────────────────────────── 读路径 ─────────────────────────────

    def list_runs(self, limit: int = 50) -> list[dict]:
        """列出最近创建的 Run（CLI `codefix runs list` 的数据源）。

        Args:
            limit: 最多返回条数（默认 50；传 0/负数时 SQLite 视为无 LIMIT，
                由调用方保证语义合法）。

        Returns:
            dict 列表，按 created_at 倒序（最新在前）；每个 dict 的键即
            runs 表列名，其中 task 与 result 已从 JSON 解析回 dict（坏数据
            降级为空 dict），success 保持 0/1 整数。

        Raises:
            sqlite3.Error: 查询失败。
        """
        with self._lock:
            # created_at 带微秒的 ISO 时间戳字典序 == 时间序，可直接倒序；
            # rowid 倒序作次序兜底防同刻度并列
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._run_row_to_dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict:
        """取单条 Run 的完整记录（CLI `codefix runs show` 的数据源）。

        Args:
            run_id: create_run 返回的 id。

        Returns:
            dict：runs 表全部列，task / result 已解析为 dict；未结算时
            result 为空 dict、finished_at 为 None。

        Raises:
            KeyError: run_id 不存在（CLI 据此报「Run 不存在」而非空对象）。

        Side Effects:
            无（只读）。
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
        # fetchone 为 None 等价于「查无此 Run」
        if row is None:
            raise KeyError(f"get_run: run_id 不存在: {run_id}")
        return self._run_row_to_dict(row)

    def get_steps(self, run_id: str) -> list[dict]:
        """取一条 Run 的全部轨迹步（人读摘要）。

        CLI 轨迹展示与「事件流缺失时的降级回退」都用本方法（规格 §13.2：
        replay 优先事件流，缺失降级读 steps 表——降级判定在 CLI 层做）。

        Args:
            run_id: 所属 Run。

        Returns:
            dict 列表按 idx 升序；args 解析回 dict，ok 转回 bool——与
            TraceStore.replay 重建的 Step 字段语义一致（AC17 要求两者一致）。

        Raises:
            KeyError: run_id 不存在（避免把「无此 Run」和「空轨迹」混淆）。

        Side Effects:
            无（只读）。
        """
        with self._lock:
            # 先确认 Run 存在：不存在的 Run 一步不剩才是异常，需要显式报错
            exists = self._conn.execute(
                "SELECT 1 FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(f"get_steps: run_id 不存在: {run_id}")
            rows = self._conn.execute(
                "SELECT * FROM steps WHERE run_id=? ORDER BY idx", (run_id,)
            ).fetchall()
        steps: list[dict] = []
        # 每行做两件反序列化：args JSON → dict；ok 的 0/1 → bool
        for r in rows:
            d = dict(r)
            d["args"] = _loads(d.get("args", ""), {})
            d["ok"] = bool(d.get("ok", 0))
            steps.append(d)
        return steps

    def get_patches(self, run_id: str) -> list[dict]:
        """取一条 Run 的全部补丁（Dashboard Diff 页 / runs show 的数据源）。

        Args:
            run_id: 所属 Run。

        Returns:
            dict 列表按 (idx, rowid) 升序——同一 idx 多个补丁时按写入先后；
            每项含 run_id / idx / file / diff / created_at。

        Raises:
            KeyError: run_id 不存在。

        Side Effects:
            无（只读）。
        """
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
            # 同 get_steps：Run 不存在是调用方错误，显式抛出
            if exists is None:
                raise KeyError(f"get_patches: run_id 不存在: {run_id}")
            rows = self._conn.execute(
                "SELECT * FROM patches WHERE run_id=? ORDER BY idx, rowid",
                (run_id,),
            ).fetchall()
        # patches 无 JSON 列，行原样转 dict 即可
        return [dict(r) for r in rows]

    # ─────────────────────────── 审批读写路径 ───────────────────────────

    def create_approval(self, req: ApprovalRequest) -> None:
        """落一单 PENDING 审批（approval 节点 interrupt 挂起时调用）。

        规格 §8.9 要求审批结果必须落库且 CLI 与 Streamlit 共用同一状态：
        本方法写「请求」，resolve_approval 写「决策」，Dashboard 的
        Approvals 页轮询 get_pending_approvals 拿到待办。

        Args:
            req: 审批请求；(req.run_id, req.step_idx) 是 approvals 表主键，
                与 interrupt 挂起点一一对应。

        Returns:
            无（仅落 PENDING 审批单，供 get_pending_approvals 轮询消费）。

        Raises:
            sqlite3.Error: 写入失败。

        Side Effects:
            INSERT OR REPLACE 一行 status="PENDING"：恢复重放同一挂起点时
            覆盖旧单重新等待决策（状态机回到初始态是正确语义）。
        """
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO approvals"
                " (run_id, idx, tool, args, status, decided_by, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    req.run_id,
                    req.step_idx,
                    req.tool,
                    _dumps(req.args),
                    _STATUS_PENDING,
                    "",
                    _now_iso(),
                ),
            )
            self._conn.commit()

    def resolve_approval(self, run_id: str, idx: int, approved: bool, by: str) -> None:
        """把一单 PENDING 审批置为 APPROVED / REJECTED（决策落库）。

        StoreGate（Streamlit 审批页）与 CLI 决策后调用；AgentRunner 拿到
        决策即 Command(resume=...) 恢复图执行。

        Args:
            run_id: 所属 Run。
            idx: 审批单步号（= ApprovalRequest.step_idx）。
            approved: True→APPROVED / False→REJECTED。
            by: 决策者标识（"auto" 门 / 用户名 / "cli"）。

        Returns:
            无（仅更新审批单状态；单子不存在时以 KeyError 显式失败）。

        Raises:
            KeyError: 该 (run_id, idx) 审批单不存在——审批流对不存在的单子
                做决策是状态机错乱，必须显式失败。

        Side Effects:
            更新 approvals 行的 status / decided_by / decided_at。
        """
        # bool → 状态字符串：True 批准，其余（含 False）一律拒绝——
        # 宁可拒绝也不放行危险工具（fail-safe 默认）
        status = "APPROVED" if approved else "REJECTED"
        with self._lock:
            cur = self._conn.execute(
                "UPDATE approvals SET status=?, decided_by=?, decided_at=?"
                " WHERE run_id=? AND idx=?",
                (status, by, _now_iso(), run_id, idx),
            )
            self._conn.commit()
        # rowcount==0 = 查无此单：抛 KeyError 让审批流尽早发现错乱
        if cur.rowcount == 0:
            raise KeyError(f"resolve_approval: 审批单不存在: {run_id}#{idx}")

    def get_pending_approvals(self) -> list[dict]:
        """列出全部待审批单（StoreGate 轮询与 Dashboard Approvals 页的数据源）。

        Args:
            无参数（全库扫描 approvals 表，按 PENDING 状态过滤）。

        Returns:
            dict 列表按 created_at 升序（先挂起先决策）；args 已解析回 dict。

        Raises:
            sqlite3.Error: 查询失败。

        Side Effects:
            无（只读）。
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM approvals WHERE status=? ORDER BY created_at, rowid",
                (_STATUS_PENDING,),
            ).fetchall()
        approvals: list[dict] = []
        # 与 get_steps 同款反序列化：args JSON → dict
        for r in rows:
            d = dict(r)
            d["args"] = _loads(d.get("args", ""), {})
            approvals.append(d)
        return approvals

    # ───────────────────────────── 私有辅助 ─────────────────────────────

    def _run_row_to_dict(self, row: sqlite3.Row) -> dict:
        """把 runs 表一行转为对调用方友好的 dict。

        Args:
            row: sqlite3.Row（已由 get_run / list_runs 查出）。

        Returns:
            dict：全部列名 → 值；其中 task 与 result 两个 JSON 列解析回
            dict（坏数据降级为空 dict），其余列原样返回。

        Raises:
            无（解析失败走降级）。

        Side Effects:
            无。
        """
        d = dict(row)
        # task 列存的是 Task 四字段 JSON；result 列存 RunResult.to_dict()
        d["task"] = _loads(d.get("task", ""), {})
        d["result"] = _loads(d.get("result", ""), {})
        return d

    def close(self) -> None:
        """关闭数据库连接（进程退出前调用；幂等，重复调用无害）。

        Args:
            无参数（幂等关闭，无需任何选项）。

        Returns:
            无（仅关闭连接并置 _closed 标记，不产出返回值）。

        Raises:
            无（已关闭时静默返回，避免析构路径抛错）。

        Side Effects:
            关闭 _conn 并置 _closed=True；WAL 的 -wal/-shm 文件由 SQLite
            在连接全部关闭时自动清理。
        """
        # 已关闭则直接返回：close 常出现在 finally / __del__ 双重路径，幂等
        if self._closed:
            return
        with self._lock:
            self._conn.close()
            self._closed = True
