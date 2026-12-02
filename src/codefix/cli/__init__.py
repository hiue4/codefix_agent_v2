"""cli 包：typer 命令行入口（run / runs / eval / mcp，规格 §8.13）。

架构位置：本包位于交互层顶端；上游是终端用户与 console script `codefix`
（pyproject 的 entry point 指向 codefix.cli.main:app）；下游只调用
core.runner 与 store 读写（分层约束 §4.1：不得直接碰 sandbox/）。

依赖边界：允许依赖 core/ 与 store/ 的公开接口；禁止 import tools/、
sandbox/ 的任何实现模块。

关键概念：
    - 「runpy 陷阱」：本 __init__ 刻意不导入 main——`python -m
      codefix.cli.main` 直接执行时，包初始化若先导入同名模块会触发
      runpy 的 "found in sys.modules" 警告。
    - 「退出码协议」：0 成功 / 1 任务失败 / 2 配置错误（§8.13）。
"""
