# CodeFix Agent

测试即奖励的编码修复 Agent：输入「仓库路径 + 一条失败的测试命令」，自主完成
**理解任务 → 定位缺陷 → 生成补丁 → 沙箱执行测试 → 反思 → 重规划 → 直到测试通过或预算耗尽**。

- **无 RAG**：代码上下文来自 traceback 栈帧 + AST 大纲 + import 符号图，零向量检索。
- **LangGraph 编排**：StateGraph + 条件边 + 子图 + Checkpointer + `interrupt`。
- **DeepSeek 主用**：默认走 DeepSeek 官方 API（OpenAI 兼容），provider 可切换。
- **全程可回放**：事件粒度 JSONL trace，`codefix runs replay` 完整重建任何一次 Run。

本仓库按 `DEV_SPEC_V2.md`（唯一权威规格）实现，本 README 是安装与验收指引。

---

## 1. 安装

要求：Python 3.11+，[uv](https://docs.astral.sh/uv/)（或任意能装 editable 包的 pip）。

```bash
# uv（推荐）
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -e ".[mcp,dev]"   # Windows
uv pip install --python .venv/bin/python -e ".[mcp,dev]"           # Linux/macOS

# 或 pip
python -m venv .venv && .venv/Scripts/python -m pip install -e ".[mcp,dev]"
```

配置密钥：

```bash
cp .env.example .env        # 填入 DEEPSEEK_API_KEY
```

配置优先级：命令行参数 > `CODEFIX_*` 环境变量 > `config/settings.yaml` > 内置默认值。

---

## 2. 运行（三种模式）

```bash
# react：最小 ReAct 循环（diagnose → decide → … → reflect）
codefix run --repo <toy_repo> --test "python -m pytest -q ." --mode react --approve auto

# plan_execute（默认）：react + plan 节点
codefix run --repo <toy_repo> --test "python -m pytest -q ." --approve auto

# multiagent：Supervisor 派活给 Locator / Repairer / Critic
codefix run --repo <toy_repo> --test "python -m pytest -q ." --mode multiagent --approve auto
```

- `--approve manual` 时写文件/补丁/命令会 `interrupt()` 挂起，终端 [y/N] 审批；拒绝后 Run 继续换策略。
- `--copy` 时先把仓库快照到 `data/workspaces/<名>-<时间戳>/`，Agent 只在副本上干活、
  原始仓库零改动——重复验收不需要人肉重置基准，修好的代码与 diff 都留在副本目录。
- 退出码：`0` 成功 / `1` 任务失败 / `2` 配置错误。
- 实时输出：rich 分步展示 Thought / Action / Observation；multiagent 额外展示 `[Supervisor] hops=N → 派给 <role>` 与补丁 diff 高亮。

查看与回放：

```bash
codefix runs list
codefix runs show <RUN_ID>
codefix runs replay <RUN_ID>     # 优先从 .events.jsonl 事件流重建（含角色归属）
```

---

## 3. 评估（四模式同台对比）

```bash
# 重建 30 条基准任务仓库（可复现，生成结果已随仓库提交）
python eval/benchmarks/generate.py [--verify]

# 四模式对比评估（single_shot 基线 + react / plan_execute / multiagent）
codefix eval --bench eval/benchmarks/tasks.jsonl --baseline single_shot
```

产出 `report-<时间戳>.json/md`——**默认带时间戳前缀，永不覆盖旧报告**；
想固定文件名才传 `--report <前缀>`（同名会覆盖）。看板 Evaluation 页自动
默认展示最新一份，历史报告在下拉里随时切换。

**快照隔离**：评估跑批对每个任务 × 模式都先快照一份仓库副本（Agent 只在副本上
执行），原始基准仓库全程零改动——跑批可无限次重复，不需要 `generate.py` 重建。
副本默认放在**项目目录** `data/workspaces/eval-<时间戳>/` 下、跑完自动清理
（不占系统盘；`codefix run --copy` 的工作区也统一在 `data/workspaces/`）；
想保留副本核对「修好的那份代码」时：

```powershell
codefix eval --bench eval/benchmarks/tasks.jsonl --baseline single_shot `
    --report report --keep-workspaces eval/workspaces
```

产出 `report-<时间戳>.json`（机读）与 `.md`（人读，含四模式对比表与失败分类）。
**成本口径**：估算值（单价取自 `settings.yaml` 的 `llm.price_input_per_m` /
`price_output_per_m`，默认人民币 ¥2/¥8 每百万 token——DeepSeek 官网定价口径，
官方调价后改配置即可），用于模式间横向比较，真实账单以平台后台为准。

> 样例：`eval/report.sample.md` 是 **OracleLLM（伪 LLM）驱动**的管道演示样例（任务子集
> = t001），顶部有显式声明——**其数字不构成真实评估结论**。真实评估请配置
> `DEEPSEEK_API_KEY` 后运行上面的 `codefix eval` 全量 30 条任务。

---

## 4. Dashboard

```bash
streamlit run src/codefix/dashboard/app.py
```

六页：Runs / Run Detail（轨迹时间线，按角色着色）/ Diff / Approvals（通过/拒绝写回
approvals 表，配合 `--approve manual` 的 Run 使用）/ Evaluation（四模式对比图）/
Overview（配置 + 角色工具矩阵）。

---

## 5. 测试与质量门

```bash
ruff check src/ eval/ tests/        # lint（line-length=100，E/F/I/N/W/UP）
pytest -m "not llm"                 # 全量测试（LLM 全部 Mock，117 条）
pytest -m llm                       # 需要真实 API Key 的用例（默认跳过）
```

测试覆盖（规格 §15 全部必含用例）：

- **Unit**：数据模型；Guard 五级校验（预算/路径/**auto 模式写 test 文件 DENY**/命令白黑名单/审批）；
  traceback 解析；AST/符号图；RunStore/TraceStore 与事件回放；diff 应用器；审批状态机；
  规划/反思 JSON 解析与回退；**supervisor 受限 JSON 与 FINISH 回退**；**AgentReport 校验蒸馏**。
- **Integration**：registry+沙箱；三种模式 FakeLLM 全流程；**locator 的 schemas 不含
  write_file**；**子图内 interrupt 审批拒绝后继续**；预算耗尽标记；分角色账单之和 == 全局。
- **E2E**：玩具仓库完整 Run；**坏 supervisor 提示词 → FINISH 回退不无限循环**；Run 级异常兜底；arun。

---

## 6. 目录结构

```
config/settings.yaml + config/prompts/   # §9/§10 全文（提示词缺失回退内置模板）
src/codefix/
  core/         types(唯一契约) state settings graph nodes runner guard planner reflector parsing
  core/agents/  supervisor / roles(角色工具矩阵) / reports / subagent / __init__(顶图)
  llm/          base_llm(协议) langchain_llm(DeepSeek主) openai_llm(回退) llm_factory
  tools/        registry + native/ 11 工具 + mcp_adapter(可选)
  context/      traceback_parser repo_map symbol_graph manager（无 RAG）
  memory/       working episodic(未接主流程) compressor
  store/        run_store trace_store checkpointer schema.sql
  hitl/         approval（Auto/CLI/Store 三门 + interrupt 桥接）
  sandbox/      subprocess(默认) docker(可选，不可用自动回退)
  cli/          typer：run / runs / eval / mcp
  dashboard/    streamlit 六页
eval/           harness metrics benchmarks/(30 任务 + generate.py) report.sample.*
scripts/        make_sample_report.py（样例报告生成）
tests/          unit / integration / e2e（FakeLLM 见 tests/fixtures/llm.py）
```

---

## 7. 验收对照（规格 §17）

| AC | 验收项 | 状态 |
|---|---|---|
| AC1 | `codefix run --approve auto` 修复注入 bug（react / plan_execute） | ✅ 等价链路：`test_runner_modes.py` 全流程用例真实跑 pytest 通过（真实 LLM 跑批需 `DEEPSEEK_API_KEY`，脚本同 CLI） |
| AC2 | `codefix eval` 产出 report.json/md 含 pass@1 与基线对比 | ✅ `eval/` 管道 + `test_eval_metrics.py` + 样例报告 |
| AC3 | Dashboard 六页 | ✅ `dashboard/app.py`（Runs/Run Detail/Diff/Approvals/Evaluation/Overview） |
| AC4 | 沙箱拦截 denied_commands | ✅ `test_guard.py::test_denied_command_substring` |
| AC5 | manual 审批拒绝后 Run 继续 | ✅ `test_multiagent_subgraph_interrupt_resume`（含子图内 interrupt） |
| AC6 | 全仓无 embedding/chromadb/faiss/sentence-transformers | ✅ grep 命中仅为 docstring 中对禁令的说明（规格 §16.2 依赖边界要求写明），零向量检索实现 |
| AC7 | 预算耗尽正确标记 | ✅ `test_runner_react_budget_exceeded`（BUDGET_EXCEEDED） |
| AC8 | ruff 零错误 + `pytest -m "not llm"` 全绿 | ✅ 117 passed / ruff clean |
| AC9 | replay 从事件流重建（含角色归属） | ✅ `test_trace_events_complete` + `test_trace_emit_and_replay` |
| AC10 | LangGraph 图 + 同 run_id 从 Checkpointer 恢复（含子图内） | ✅ interrupt→Command(resume) 全链路用例 |
| AC11 | 全模块中文 docstring（§16.2 模板） | ✅ 各模块按五要素/四要素/六段模板 |
| AC12 | supervisor 只输出受限 JSON；解析失败回退 FINISH | ✅ `test_supervisor_garbage_falls_back_to_finish` 等 4 条 |
| AC13 | 权限隔离：locator 无 write_file/apply_patch；critic 无写工具；supervisor 无工具 | ✅ `test_role_tools_matrix` + `test_build_role_registry_locator_no_write` |
| AC14 | 坏 supervisor 提示词 → MAX_HOPS/FINISH，不无限循环 | ✅ `test_e2e_broken_supervisor_prompt_still_terminates` + `test_multiagent_max_hops_loop_guard` |
| AC15 | auto 模式写 test 文件 DENY | ✅ `test_auto_mode_write_test_file_denied` + 全链路 `test_runner_react_deny_loop_recovers` |
| AC16 | usage_by_agent 各角色之和 == 全局 | ✅ `test_multiagent_full_success`（含 supervisor 分账） |
| AC17 | 完整事件流 + replay 与 steps 表一致 | ✅ `test_runner_trace_events_complete` |
| AC18 | 四模式对比报告 | ✅ `test_report_markdown_contains_four_mode_table` + 样例报告 |
| AC19 | 注释规范抽查 | ✅ 随机抽 10 函数六段齐全 / 3 模块五要素齐全（§16.2 E 流程） |

### 实现与规格的两处已注明偏差

1. **状态键名**：规格 §7.5 的 `_result` / `_last_elapsed_ms` 在 LangGraph 中会被当作
   私有通道丢弃（实测 get_state 的 values 直接消失），已改名 `run_result` /
   `last_elapsed_ms`，语义不变（`core/state.py` 模块 docstring 注明）。
2. **归约器写法**：langgraph 1.x 不再导出 `add`，`Annotated[list, add]` 统一写作
   `Annotated[list, operator.add]`（合并语义相同，已实测验证）。

---

## 8. 扩展点（规格 §18，本期未实现）

子 Agent 并行执行；多语言仓库；远程沙箱；Postgres Checkpointer；EpisodicMemory
接入主流程；真实 Issue 扩充基准。
