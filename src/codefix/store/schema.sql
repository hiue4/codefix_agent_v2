-- =====================================================================
-- CodeFix Agent 存储层建表脚本（规格 §8.11 四张表原文 + 索引）。
--
-- 使用方式：RunStore.__init__ 读取本文件并 executescript（幂等，可重复执行）；
--           本文件缺失时 run_store.py 用内嵌同文 SQL 兜底，两处必须保持一致。
--
-- 表设计总览：
--   runs       一次 Run 的头记录（创建时插入，finalize 时回填结果列）；
--   steps      轨迹人读摘要行，(run_id, idx) 为主键，与事件流 tool_result 一一对应；
--   patches    每个补丁一行（无主键：同一 Run 内可能多次补同一文件）；
--   approvals  审批单状态机 PENDING → APPROVED / REJECTED。
--
-- runs 表列说明：
--   run_id             Run 唯一 id（new_id("run-")，同时是 LangGraph thread_id）。
--   repo               任务仓库路径（Task.repo_path 原样字符串）。
--   task               Task 其余字段的 JSON（test_command/description/task_id）。
--   mode               运行模式：react | plan_execute | multiagent。
--   status             终态 = RunStatus 值；创建后未结算前为存储层中间态 "RUNNING"。
--   success            测试是否通过（0/1，测试即奖励的唯一裁判）。
--   steps              总步数（finalize 回填）。
--   prompt_tokens      提示 token 累计。
--   completion_tokens  补全 token 累计。
--   cost_usd           近似单价估算成本（仅相对比较，非账单）。
--   duration_ms        Run 总耗时（毫秒）。
--   result             RunResult.to_dict() 的完整 JSON（含 patches/usage_by_agent）。
--   created_at         创建时间，ISO 8601 带时区。
--   finished_at        结算时间，ISO 8601 带时区；未结算为 NULL。
--
-- steps 表列说明：
--   run_id / idx       联合主键：Run 内步号从 0 单调递增（multiagent 父子图共用序列）。
--   state              写入该步的图节点名（§5.3 语义约定），如 decide/record/supervisor。
--   agent              multiagent 模式下产出该步的角色名；单 Agent 模式为空串。
--   thought            该步的思考/理由摘要。
--   tool               调用的工具名；非工具步为空串。
--   args               工具参数的 JSON 字符串（ensure_ascii=False）。
--   observation        工具观察结果文本（已按 max_output_chars 截断）。
--   ok                 该步是否成功（0/1）。
--   elapsed_ms         该步耗时（毫秒）。
--   tokens             该步消耗 token（提示+补全）。
--   created_at         落库时间，ISO 8601 带时区。
--
-- patches 表列说明：
--   run_id / idx       归属 Run 与触发该补丁的步号（无主键，见上）。
--   file               被修改文件的仓库相对路径。
--   diff               unified diff 文本。
--   created_at         落库时间，ISO 8601 带时区。
--
-- approvals 表列说明：
--   run_id / idx       联合主键：审批单按 (Run, 步号) 定位，与 interrupt 挂起点对应。
--   tool               请求审批的工具名。
--   args               工具参数的 JSON 字符串。
--   status             PENDING | APPROVED | REJECTED（ApprovalStatus 值）。
--   decided_by         决策者标识（auto 门 / 用户名），未决策为空串。
--   created_at         挂起时间，ISO 8601 带时区。
--   decided_at         决策时间，ISO 8601 带时区；未决策为 NULL。
--
-- 以下四条 CREATE TABLE 与规格 §8.11 原文逐字一致，不得改动：
-- =====================================================================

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

-- =====================================================================
-- 索引（§8.11 未列出，按读路径补齐；均为 IF NOT EXISTS，可重复执行）：
--   idx_runs_created_at   list_runs 按 created_at 倒序取最近 N 条；
--   idx_patches_run       get_patches 按 (run_id, idx) 过滤排序（patches 无主键）；
--   idx_approvals_status  get_pending_approvals 按状态扫待审批单。
--   说明：steps / approvals 的 (run_id, idx) 主键已自动建索引，无需重复。
-- =====================================================================

CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs (created_at);
CREATE INDEX IF NOT EXISTS idx_patches_run ON patches (run_id, idx);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals (status);
