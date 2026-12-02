"""沙箱子包入口：create_sandbox 工厂 + 契约类型的统一再导出。

架构位置：上游是 core/runner（_prepare_for_task 组装任务依赖时调工厂）与
tools/native/ 的 run_command / run_tests（经 Sandbox.run 执行）；下游是本包
三个实现模块（base_sandbox / subprocess_sandbox / docker_sandbox）。交互层
（cli/、dashboard/）按规格 §4.1 不得直接碰本包，一律经 runner 转手。

依赖边界：允许依赖本包模块与 core/settings.py 的 SandboxSettings（工厂
签名的类型注解）；禁止依赖 tools/、store/、llm/、cli/ 等业务模块。

关键概念：
    - 「工厂 + 探测 + 回退」：type=docker 时先探 available()（CLI 与 daemon
      是否就绪），不可用且 allow_fallback=True 则回退 subprocess 并记警告
      日志（规格 §12.2 / §14 的降级路径）。工厂刻意做成**全函数**：任何
      配置组合都返回一个 Sandbox 实例、不抛异常——调用方（并行开发中的
      tools 模块）无需为构造失败写防御代码。
    - 「allow_fallback=False 且 docker 不可用」：返回 docker 实例本身，
      其后每次 run 都会得到 ok=False 的 CommandResult（stderr 带失败原因），
      效果上等价于规格 §14 的「Run 失败」，由上层依据连续失败结果收尾。
"""

from __future__ import annotations

import logging

from codefix.core.settings import SandboxSettings

from .base_sandbox import CommandResult, Sandbox
from .docker_sandbox import DockerSandbox
from .subprocess_sandbox import SubprocessSandbox

logger = logging.getLogger(__name__)
"""本包的结构化日志出口（警告走 stderr，规格 §13.2）；observability/
logger.py 落地后可统一接管 handler，此处先用标准 logging 保证零依赖。"""

__all__ = [
    "CommandResult",
    "DockerSandbox",
    "Sandbox",
    "SubprocessSandbox",
    "create_sandbox",
]


def create_sandbox(settings: SandboxSettings, repo_root: str) -> Sandbox:
    """按配置构造沙箱实例（docker 先探测、不可用可回退 subprocess）。

    这是 tools/runner 获取沙箱的唯一入口：并行开发中的 tools 模块按
    「create_sandbox(settings, repo_root) → Sandbox.run(...)」签名调用，
    本函数保证任何输入组合都返回可用或「自证失败」的实例，不抛异常。

    Args:
        settings: 沙箱配置节（settings.sandbox）。消费字段：type
            （subprocess | docker）、allow_fallback（docker 不可用时的
            回退开关，默认 True）、image 与 network（仅 docker 版用）。
        repo_root: 目标仓库根目录（宿主路径）。两个实现都以它为 cwd 夹紧
            基准 / 挂载源，随 Task 逐个传入，保证多仓库评估互不串扰。

    Returns:
        Sandbox 实例，三种结局：
        1. type=subprocess（或未知类型的防御性兜底）→ SubprocessSandbox；
        2. type=docker 且 available() → DockerSandbox；
        3. type=docker 不可用：allow_fallback=True → 回退 SubprocessSandbox
           并记警告；allow_fallback=False → 仍返回 DockerSandbox（其 run
           每次得到 ok=False 的结果，等价规格 §14 的「Run 失败」路径，
           由上层判定收尾）。

    Raises:
        无（工厂是全函数：docker 探测失败、配置异常见 Returns 第 3 条，
        全部折算为返回值而非异常，调用方无需 try/except）。

    Side Effects:
        type=docker 时派生一次 `docker info` 探测子进程（至多阻塞 10 秒，
        见 docker_sandbox._PROBE_TIMEOUT_SECONDS）；回退发生时写一条
        WARNING 日志到 stderr。

    Example:
        >>> from codefix.core.settings import SandboxSettings
        >>> sandbox = create_sandbox(SandboxSettings(), "D:/repo")
        >>> sandbox.name
        'subprocess'
    """
    # docker 类型必须先探 daemon：镜像可能没拉、Docker Desktop 可能没开，
    # 直接返回会在每次 run 时才暴露问题（此时 Run 已开跑，降级成本更高）
    if settings.type == "docker":
        docker = DockerSandbox(settings, repo_root)
        # 探测通过：真正用 docker，隔离性完整（网络/文件系统双隔离）
        if docker.available():
            return docker
        # daemon 不响应但配置允许回退 → 切 subprocess 并记警告（规格 §14
        # 的降级路径；subprocess 无文件系统/网络隔离，见其模块 docstring）
        if settings.allow_fallback:
            logger.warning(
                "docker 沙箱不可用（CLI 缺失或 daemon 未响应），"
                "按 allow_fallback=True 回退 subprocess 沙箱"
            )
            return SubprocessSandbox(settings, repo_root)
        # 不允许回退：返回 docker 实例本身——工厂保持全函数不抛异常；
        # 其 run() 将持续产出 ok=False 的 CommandResult（stderr 带原因），
        # 上层据此收敛为 Run 失败（规格 §14「否则 Run 失败」的落地形态）
        logger.warning(
            "docker 沙箱不可用且 allow_fallback=False，后续命令执行将持续失败"
        )
        return docker
    # subprocess 类型；未知 type 也防御性走这里——settings 加载层已做枚举
    # 校验（ConfigError），能走到本分支的未知值只剩绕过加载层的构造调用
    return SubprocessSandbox(settings, repo_root)
