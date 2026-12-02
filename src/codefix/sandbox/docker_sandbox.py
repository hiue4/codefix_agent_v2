"""Docker 容器沙箱（可选）——把命令关进一次性容器执行，隔离性远强于 subprocess。

架构位置：本模块属于 sandbox/ 实现层，上游是 create_sandbox 工厂（type=docker
时构造，且工厂会先探 available() 决定是否真用它）与 tools/native/ 的
run_command / run_tests；下游依赖本包的 base_sandbox（共享执行器）与标准库。

依赖边界：允许依赖标准库、base_sandbox 与 core/settings.py 的
SandboxSettings；禁止依赖 tools/、store/、llm/ 等业务模块。本模块通过调用
外部 docker CLI 干活，但不引入任何 docker SDK 依赖。

关键概念：
    - 「一次性容器」：docker run --rm 用完即删，不留容器尸体、无状态残留；
      与 LangGraph Checkpointer 的「可恢复」无关，沙箱刻意做成不可恢复。
    - 「挂载即边界」：宿主仓库整个挂到容器 /workspace 且 -w /workspace，
      容器内只见这一份文件；run() 的 cwd 参数因此被忽略——宿主相对路径在
      容器里没有意义，一律以挂载点为工作目录。
    - 「失败不抛异常」：docker CLI 缺失、daemon 未响应、镜像拉不下来等一切
      执行失败都折算为 ok=False 的 CommandResult（规格 §12.2 / §14），由
      上层折算成错误观察或触发工厂回退。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from codefix.core.settings import SandboxSettings

from .base_sandbox import CommandResult, Sandbox, execute_process

_PROBE_TIMEOUT_SECONDS = 10
"""available() 探测 daemon 的超时上限（单位：秒）。来源：本模块自定的探测
预算（规格未规定）——daemon 停摆时 10 秒足够判定「无响应」，又不至于让
create_sandbox 工厂在启动期卡太久。"""


class DockerSandbox(Sandbox):
    """Docker 容器沙箱（settings.sandbox.type=docker 的可选实现）。

    职责一句话：为每条命令起一个「断网（默认）、限额、仓库挂载」的一次性
    容器并在其中执行，宿主侧只与 docker CLI 打交道。

    关键属性（含单位与默认值）：
        name: 类属性，固定 "docker"，落 trace / 日志标识沙箱类型。
        _settings: 构造时注入的 SandboxSettings；实际消费 image（默认
            "python:3.11-slim"）与 network（默认 False）两个字段。
        _repo_root: 仓库根绝对路径（Path）；挂载 -v 的左端来源。

    生命周期：由 create_sandbox 工厂在探测通过后构造；无句柄需关闭
    （容器由 --rm 自清），实例可跨命令复用，每次 run 独立起一个容器。

    并发与可变状态：__init__ 后无可变共享状态；run() 顺序多次调用安全，
    不内置锁（runner 单线程 invoke，天然串行）。

    局限：run() 超时杀的是宿主侧 docker CLI 客户端进程；容器本体由 daemon
    在其主进程结束后按 --rm 清理，极端情况下可能短暂残留。
    """

    name = "docker"

    def __init__(self, settings: SandboxSettings, repo_root: str) -> None:
        """按配置与仓库根构造 docker 沙箱实例（不做任何探测）。

        Args:
            settings: 沙箱配置；本实现消费 image（容器镜像名）与 network
                （False 时容器加 --network none）两个字段。
            repo_root: 目标仓库根目录（宿主路径），将整体挂载到容器内
                /workspace；resolve 成绝对路径以便 docker 正确挂载。

        Returns:
            无返回值（构造器）。

        Raises:
            无（resolve 的罕见 OSError 被吞掉、原样保留路径；构造阶段
                刻意不做 docker 探测——探测是 available() 的职责，工厂
                会显式调用它）。

        Side Effects:
            仅写实例属性；不触盘、不派生进程、不连 daemon。

        Example:
            >>> sandbox = DockerSandbox(SandboxSettings(), "D:/repo")
        """
        self._settings = settings
        try:
            # resolve 成绝对路径：docker -v 需要确定的宿主端挂载源；
            # 相对路径会按 daemon 进程的 cwd 解析，那不是我们想要的
            self._repo_root = Path(repo_root).resolve()
        except OSError:
            # 解析失败（罕见）：原样保留，run() 失败时会折算为 ok=False
            self._repo_root = Path(repo_root)

    def available(self) -> bool:
        """探测 docker CLI 存在且 daemon 响应（docker info 退出码 0）。

        Args:
            无参数。

        Returns:
            True=CLI 存在且 daemon 在响应（可安全 run）；False=CLI 缺失、
            daemon 未启动或探测超时（工厂据此决定回退 subprocess）。

        Raises:
            无（CLI 不存在抛的 FileNotFoundError 与探测超时都被吞掉折算
            为 False——「不可用」本身就是合法返回值，不该以异常上行）。

        Side Effects:
            派生一次短生命周期的 `docker info` 探测子进程（至多阻塞
            _PROBE_TIMEOUT_SECONDS = 10 秒）。

        Example:
            >>> DockerSandbox(SandboxSettings(), "D:/repo").available()
            False  # 宿主未装 docker 时的典型返回
        """
        try:
            probe = subprocess.run(
                ["docker", "info"],
                capture_output=True,
                timeout=_PROBE_TIMEOUT_SECONDS,
                check=False,  # 探测的意义就是拿退出码，不把非 0 当异常
            )
        except (OSError, subprocess.TimeoutExpired):
            # CLI 未安装（FileNotFoundError ⊂ OSError）/ daemon 无响应：
            # 折算 False，交给工厂走回退分支
            return False
        return probe.returncode == 0

    def run(self, command: str, *, cwd: str, timeout: int = 120) -> CommandResult:
        """在一次性容器中执行命令（cwd 被忽略，容器内一律 /workspace）。

        Args:
            command: 完整命令字符串；在容器内经 `sh -lc` 解释（规格 §12.2
                固定载体），可含 && / 管道等 shell 语法。
            cwd: **本实现忽略**。宿主路径在容器内并无意义：仓库已整体挂载
                到 /workspace 且 -w 已指向它（保留参数只为对齐 Sandbox
                接口签名，便于 tools 层无差别调用两种沙箱）。
            timeout: 超时上限，单位秒，默认 120（契约签名固定值，与
                settings.sandbox.command_timeout_seconds 默认一致）。

        Returns:
            CommandResult：容器内命令退出码 0 且未超时才 ok=True；docker
            CLI 缺失 / daemon 失联 / 镜像不存在等一切失败都转 ok=False
            （exit_code=None 或容器退出码），绝不抛异常（规格 §12.2）。

        Raises:
            无（execute_process 已吞掉一切执行异常转结果对象）。

        Side Effects:
            起一个真实容器（--rm 用完即删）；仓库以挂载方式暴露给容器；
            阻塞调用线程至多 timeout 秒。

        Example:
            >>> r = sandbox.run("python -c 'print(1)'", cwd=repo_root)
            >>> r.ok  # 宿主装好 docker 且镜像就位时为 True
            True
        """
        # 统一 docker run 骨架（规格 §12.2 固定形态）：
        # --rm 用完即删；限额与断网参数见逐行注释
        argv: list[str] = [
            "docker",
            "run",
            "--rm",
            # 容器内存上限 2 GiB（单位 g=GiB；来源：规格 §12.2 固定值）
            "--memory",
            "2g",
            # CPU 配额 2 核（来源：规格 §12.2 固定值）
            "--cpus",
            "2",
            # 宿主仓库整体挂载到 /workspace（容器唯一可见的宿主目录）；
            # Windows 盘符路径直接交给 docker CLI，Docker Desktop 会处理
            "-v",
            f"{self._repo_root}:/workspace",
            # 容器内工作目录固定为挂载点——run 的 cwd 参数因此无意义
            "-w",
            "/workspace",
        ]
        # 默认 network=False：断网容器跑测试更接近离线可复现环境，也杜绝
        # 被测代码偷偷外联（规格 §12.2 / §9 sandbox.network 默认 false）
        if not self._settings.network:
            argv += ["--network", "none"]
        # 镜像与命令体放最后：image 之后的所有 token 都归容器内 sh 解释
        argv += [self._settings.image, "sh", "-lc", command]
        # env=None：docker CLI 进程继承宿主环境无妨——不带 -e 时容器内
        # 不会继承任何宿主环境变量，密钥进不了沙箱
        return execute_process(
            argv, cwd=str(self._repo_root), env=None, timeout=timeout
        )
