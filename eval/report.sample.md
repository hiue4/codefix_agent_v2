> ⚠️ **样例声明**：本报告由 scripts/make_sample_report.py 的 OracleLLM（伪 LLM，对任务内嵌正确修复）驱动生成，任务子集 = {t001}，仅用于演示报告格式与评估管道连通性。**pass@1 数字不构成真实评估结论**；真实评估请在配置 DEEPSEEK_API_KEY 后运行：
> `codefix eval --bench eval/benchmarks/tasks.jsonl --baseline single_shot`

# CodeFix Agent 评估报告

- 任务总数: 3｜通过: 3｜pass@1: 100.0%
- 平均步数: 3.7｜平均 tokens: 1250｜平均成本: $0.0007｜平均耗时: 651ms
- 工具调用合法率: 100.0%｜审批触发率: 100.0%

## 四模式对比

| 模式 | pass@1 | avg_steps | avg_tokens | avg_cost_usd | avg_duration_ms |
|---|---|---|---|---|---|
| single_shot | 100.0% | 1.0 | 150 | $0.0000 | 579ms |
| react | 100.0% | 3.0 | 750 | $0.0004 | 611ms |
| plan_execute | 100.0% | 3.0 | 900 | $0.0005 | 660ms |
| multiagent | 100.0% | 5.0 | 2100 | $0.0011 | 682ms |
