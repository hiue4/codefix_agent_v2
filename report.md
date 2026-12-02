# CodeFix Agent 评估报告

- 任务总数: 90｜通过: 83｜pass@1: 92.2%
- 平均步数: 7.4｜平均 tokens: 15440｜平均成本: $0.0052｜平均耗时: 11543ms
- 工具调用合法率: 87.3%｜审批触发率: 98.9%

## 四模式对比

| 模式 | pass@1 | avg_steps | avg_tokens | avg_cost_usd | avg_duration_ms |
|---|---|---|---|---|---|
| single_shot | 100.0% | 1.0 | 213 | $0.0000 | 1213ms |
| react | 100.0% | 6.0 | 13916 | $0.0046 | 10321ms |
| plan_execute | 100.0% | 3.0 | 8707 | $0.0029 | 6209ms |
| multiagent | 76.7% | 13.3 | 23696 | $0.0082 | 18098ms |

## 失败分类

| task_id | 模式 | 分类 | run_id |
|---|---|---|---|
| t007 | multiagent | tool_error | run-d0b190dacf80 |
| t008 | multiagent | tool_error | run-b295a51bd004 |
| t012 | multiagent | budget_exceeded | run-66d60a5c6f9f |
| t013 | multiagent | tool_error | run-6827bd3ddccf |
| t019 | multiagent | tool_error | run-4a29635e90ae |
| t023 | multiagent | budget_exceeded | run-e7d0ecbfc890 |
| t028 | multiagent | test_still_failing | run-bd173799bd91 |
