"""CodeFix Agent——测试即奖励的编码修复 Agent（包根）。

架构位置：本包是整个可安装单元（pip 包 codefix-agent）的根；上游是
cli/main.py（console script `codefix`）与 dashboard/app.py（streamlit），
它们是仅有的两个入口；其余子包全部是被入口调用的实现层。

依赖边界：包内分层约束（规格 §4.1）——交互层（cli/dashboard）只调用
core.runner 与 store 读写，不直接碰 sandbox/tools；模块间只经
core/types.py 的数据模型与公开接口交互。

关键概念：
    - 「测试即奖励」：run_tests 的退出码是成功判定的唯一权威来源，
      任何 LLM 自称完成都不算数。
    - 「无 RAG」：上下文构建只用 traceback 栈帧 + AST 大纲 + import
      符号图，全仓禁止向量检索 / embedding。

子包速览：
    core（契约+编排）/ llm / tools / context / memory / store / hitl /
    sandbox / cli / dashboard。
"""
