"""Streamlit Dashboard 包入口：六页可视化控制台（规格 §8.14）。

架构位置：本包属于展示层（dashboard/），上游是 `streamlit run` 的最终用户；
下游是同包 app.py（唯一实现模块）——它再向下调用 core/settings.py
（load_settings 只读配置）、core/agents/roles.py 的 ROLE_TOOLS 常量、
store/ 的 RunStore / TraceStore（只读查询 + Approvals 页的
resolve_approval 审批写回），以及 codefix CLI 子进程（Runs 页「新任务」
表单经 subprocess.Popen 委托 `codefix run`）。

依赖边界：允许依赖 streamlit / plotly 与上述只读接口；本包禁止导入
core/runner.py、core/graph.py、llm/、tools/、sandbox/ 等任何 Agent 业务
实现——Dashboard 不得内联 Agent 业务逻辑（规格 §8.14 约束），运行任务、
调用 LLM、执行工具一律由 CLI 子进程完成。

关键概念：
    - 「函数分页」：六页全部实现在单文件 app.py 内的独立渲染函数中，
      st.sidebar.radio 切换、dispatch 字典分发；不引入多文件路由。
    - 「短开短关」：RunStore 连接每次页面渲染用 with 上下文打开、
      finally close，不做跨渲染缓存长连接——Streamlit 的 rerun 模型下
      长连接既无收益又占 SQLite 文件锁。
    - 「只读 + 审批写回」：仅 Approvals 页允许写库（resolve_approval），
      其余页面全部只读；这是 Dashboard 与 Agent Runner 并存互不干扰的
      边界约定（规格 §8.14 约束原文）。
"""
