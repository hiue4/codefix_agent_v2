"""eval 包：可复现基准与评估框架（规格 §8.12 / §11）。

架构位置：本包位于仓库根（不在 src/codefix 安装包内，规格 §6 目录结构），
上游是 CLI 的 codefix eval 命令与 pytest（tests/eval 系列）；下游调用
codefix.core.runner（三种 Agent 模式）与 codefix.llm（single_shot 基线）。

依赖边界：允许依赖已安装的 codefix 包与标准库；禁止反向被 codefix 包 import
（CLI 用 sys.path 注入延迟导入本包，防止安装包耦合仓库布局）。
"""

from eval.harness import EvalHarness
from eval.metrics import EvalReport

__all__ = ["EvalHarness", "EvalReport"]
