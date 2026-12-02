"""默认受限 subprocess 沙箱——宿主进程内直接派生受限子进程执行命令。

架构位置：本模块属于 sandbox/ 实现层，上游是 create_sandbox 工厂（默认类型、
也是 docker 不可用时的回退目标）与 tools/native/ 的 run_command / run_tests；
下游依赖本包的 base_sandbox（共享执行器）与标准库（os / pathlib）。

依赖边界：允许依赖标准库、base_sandbox 与 core/settings.py 的
SandboxSettings；禁止依赖 tools/、store/、llm/ 等业务模块（同 base_sandbox
的分层约束）。

关键概念与安全局限（规格 §12.1 强制写明）：
    - 本沙箱**没有真正的文件系统隔离**（子进程能读宿主任意可读文件），
      **也没有网络隔离**（子进程可访问宿主网络）。安全边界主要靠上层
      Guard（命令白/黑名单、路径校验）与 HITL 审批兜底；本层提供的是
      纵深防御的降额措施：cwd 夹紧仓库内、环境变量白名单、POSIX rlimit、
      强制超时。
    - 「环境变量白名单」：子进程环境从零构造，只拷贝白名单键。宿主的
      DEEPSEEK_API_KEY / OPENAI_API_KEY 等密钥一律不进子进程，防止被测试
      命令或被测代码读走泄密。
    - 「cwd 夹紧」：调用方传入的 cwd 经 resolve() 后必须落在仓库根内，
      否则改用仓库根——防 ../ 越界穿越（Guard 已拦一层，这里是防御性兜底）。
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from codefix.core.settings import SandboxSettings

from .base_sandbox import CommandResult, Sandbox, execute_process

_ENV_WHITELIST: tuple[str, ...] = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TEMP",
    "TMP",
    "SYSTEMROOT",
)
"""子进程环境变量透传白名单（来源：规格 §12.1 / §9 sandbox 配置节）。
白名单之外的宿主变量（尤其各类 API Key）一律不进子进程。Windows 上
SYSTEMROOT 必须透传，否则子进程（python / cmd）可能根本起不来。"""


def _translate_posix_to_cmd(command: str) -> str:
    """把命令头里的 POSIX 常用命令映射为 Windows cmd 等价物。

    Args:
        command: 原始命令串（可能是 `ls -la`、`cat a.py`、`grep x *.py`）。

    Returns:
        命令头被替换后的命令串；非 POSIX 命令或非 Windows 场景原样返回。

    Side Effects:
        无（纯字符串映射）。

    Example:
        >>> _translate_posix_to_cmd("ls -la")
        'dir '
        >>> _translate_posix_to_cmd("cat a.py")
        'type a.py'

    Notes:
        为什么需要：LLM 的输出习惯是 POSIX（`ls`/`cat`/`grep`），而完成
        任务的宿主可能是 Windows（cmd 没有这些命令）。实测（t007 轨迹）
        模型连续两次 `ls -la` 都因「不是内部或外部命令」失败，白烧两步
        预算。此处做最小兼容映射，让 OS 无关的 Agent 习惯可用。
    """
    head, _, rest = command.partition(" ")
    base = head.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    mapping = {"ls": "dir", "cat": "type", "grep": "findstr", "rm": "del", "cp": "copy"}
    target = mapping.get(base.lower())
    if target is None:
        # 非 POSIX 命令（python/pytest/git...）：原样交给 cmd
        return command
    tokens = rest.split()
    # 参数兼容：POSIX 风格 flag（-la / -n / -r）cmd 不认，按命令逐类转换
    if target == "dir":
        # dir 无需 flag 即列目录；丢弃 -xxx 形式的 flag，保留路径参数
        kept = [t for t in tokens if not t.startswith("-")]
        return f"dir {' '.join(kept)}".rstrip()
    if target == "findstr":
        # findstr 的 flag 是 /N /I /S：转换常见的 -n/-i/-r
        flag_map = {"-n": "/N", "-i": "/I", "-r": "/S", "-rn": "/S /N"}
        converted = [flag_map.get(t.lower(), t) for t in tokens if not t.startswith("--")]
        return f"findstr {' '.join(converted)}".rstrip()
    # cat/rm/cp：去掉 POSIX flag（cmd 的 type/del/copy 不需要它们）
    kept = [t for t in tokens if not t.startswith("-")]
    return f"{target} {' '.join(kept)}".rstrip()


def _make_rlimit_preexec() -> Callable[[], None]:
    """构造 POSIX 子进程的资源限制钩子（fork 后、exec 前在子进程内执行）。

    rlimit 是内核级资源限额，比任何用户态超时都硬——命令即使逃避了外层
    超时（如 fork 出脱离进程组的孤儿子进程），内核仍会在 CPU 配额耗尽时
    杀掉它。三个限额数字全部来自规格 §12.1。

    Args:
        无参数（限额是规格固定的常量，不需要运行时定制）。

    Returns:
        一个无参可调用对象，交由 base_sandbox.execute_process 在 fork 后
        exec 前调用；其后再由执行器自动补 os.setsid()。

    Raises:
        无（返回闭包本身不执行 setrlimit，真正执行时的异常发生在子进程
        侧、无法传回父进程）。

    Side Effects:
        无（仅构造闭包）；闭包被执行时才会真正调用 setrlimit 改子进程限额。

    Example:
        >>> preexec = _make_rlimit_preexec()  # 交 execute_process 的 preexec_fn 参数
    """

    def _preexec() -> None:
        """在子进程内设置三条 rlimit（CPU / 虚拟内存 / 单文件写入上限）。

        Args:
            无参数（三条限额是规格 §12.1 固定常量，取值来源见外层
            _make_rlimit_preexec 的 docstring）。

        Returns:
            无（fork 后 exec 前在子进程内执行，仅调用 setrlimit）。
        """
        # 局部导入：resource 是 POSIX 专属模块，Windows 上 import 即失败，
        # 放在函数内保证本文件在 Windows 也能被 import
        import resource

        # CPU 60 秒（软硬限额一致，单位：秒）：防死循环命令吃满宿主 CPU；
        # 来源：规格 §12.1。外层 run(timeout) 默认 120s，此值只兜孤儿进程
        resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
        # 虚拟内存 2 GiB（2*1024^3 字节）：防内存泄漏命令拖垮宿主；
        # 来源：规格 §12.1
        mem_bytes = 2 * 1024**3
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        # 单文件写入 64 MiB（64*1024^2 字节）：防测试产物/日志撑爆磁盘；
        # 来源：规格 §12.1
        fsize_bytes = 64 * 1024**2
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))

    return _preexec


class SubprocessSandbox(Sandbox):
    """受限 subprocess 沙箱（settings.sandbox.type=subprocess 的默认实现）。

    职责一句话：在宿主上派生一个「cwd 夹在仓库内、环境只剩白名单、POSIX
    下带 rlimit、强制超时杀进程组」的子进程来执行命令。

    关键属性（含单位与默认值）：
        name: 类属性，固定 "subprocess"，落 trace / 日志标识沙箱类型。
        _settings: 构造时注入的 SandboxSettings，只读使用（本实现实际
            只消费其中的语义默认值，命令白/黑名单由 Guard 层执行）。
        _repo_root: 仓库根绝对路径（Path）；一切 cwd 越界判定的基准。

    生命周期：由 create_sandbox 工厂构造（runner._prepare_for_task 每个
    任务调一次）；无句柄需关闭，实例可跨命令复用直到任务结束被丢弃。

    并发与可变状态：__init__ 后无可变共享状态；run() 可顺序多次调用，
    不内置锁（runner 单线程 invoke，天然串行）。

    安全局限（规格 §12.1 强制写明）：无真正文件系统 / 网络隔离，安全边界
    主要靠 Guard + 审批，本类只提供降额的纵深防御（见模块 docstring）。
    """

    name = "subprocess"

    def __init__(self, settings: SandboxSettings, repo_root: str) -> None:
        """按配置与仓库根构造沙箱实例（仓库根 resolve 为越界判定基准）。

        Args:
            settings: 沙箱配置（类型 / 白名单 / 超时等）。命令白黑名单不在
                本层执行（Guard 层职责），本实现只继承其超时语义默认值。
            repo_root: 目标仓库根目录（宿主路径）。resolve 成绝对路径存下，
                之后每次 run 的 cwd 都以它为夹紧基准。

        Returns:
            无返回值（构造器）。

        Raises:
            无（resolve 的罕见 OSError 被吞掉、原样保留路径——后续
            _safe_cwd 会再做一次防御性判定，不在此处炸构造）。

        Side Effects:
            仅写实例属性；不触盘、不派生进程。

        Example:
            >>> sandbox = SubprocessSandbox(SandboxSettings(), "D:/repo")
        """
        self._settings = settings
        try:
            # resolve 成绝对路径：越界判定必须基于规范化路径，否则
            # "D:\repo\..\other" 这类写法能骗过朴素的前缀比较
            self._repo_root = Path(repo_root).resolve()
        except OSError:
            # 解析失败（路径含非法字符等罕见情形）：原样保留，交给
            # _safe_cwd 的二次防御兜底
            self._repo_root = Path(repo_root)

    def available(self) -> bool:
        """探测本沙箱是否可用；subprocess 能力内建于 Python，恒可用。

        Args:
            无参数。

        Returns:
            恒 True——subprocess 是标准库能力，不存在「CLI 缺失 / daemon
            未响应」的不可用场景。本方法存在的意义是补齐 Sandbox 接口，
            让 create_sandbox 工厂能对两种实现做同构的探测调度。

        Raises:
            无（无任何可失败的操作）。

        Side Effects:
            无（不做探测、不派生进程）。

        Example:
            >>> SubprocessSandbox(SandboxSettings(), "D:/repo").available()
            True
        """
        # 恒真：作为 docker 不可用时的回退目标，它自己必须永远「在场」
        return True

    def run(self, command: str, *, cwd: str, timeout: int = 120) -> CommandResult:
        """夹紧 cwd → 过滤环境 → 经 shell 载体派生受限子进程执行命令。

        Args:
            command: 完整命令字符串（可含 && / 管道等 shell 语法）。命令
                白/黑名单不在本层判定（Guard 层职责，规格 §8.8 第 4 条）。
            cwd: 期望工作目录。resolve 后必须等于仓库根或在其内，否则
                忽略传入值、强制改用仓库根（任务契约的「越界即夹回」）。
            timeout: 超时上限，单位秒，默认 120（契约签名固定值，与
                settings.sandbox.command_timeout_seconds 默认一致）。

        Returns:
            CommandResult：超时杀整个进程组；输出截断到 200_000 字符；
            启动失败（sh 缺失 / cwd 非法）转 ok=False、exit_code=None。

        Raises:
            无（execute_process 已吞掉一切执行异常转结果对象）。

        Side Effects:
            真实派生子进程执行命令（可能读写仓库工作区）；阻塞调用线程
            至多 timeout 秒。

        Example:
            >>> r = sandbox.run("python -c 'print(1)'", cwd=repo_root)
            >>> r.ok
            True
        """
        # 命令载体分平台：POSIX 经 sh -lc（-l 登录 shell 加载环境、-c 执行
        # 命令串，任务契约要求）；Windows 无 sh，用 cmd /s /c 承担同等角色
        if os.name == "posix":
            # POSIX：先设 rlimit，setsid 由执行器自动补齐（进程组扑杀前提）；
            # 列表形式即可——exec 不做引号二次解释，命令串原样成为 sh 的
            # 第三个参数，不存在转义损耗
            preexec = _make_rlimit_preexec()
            argv: list[str] | str = ["sh", "-lc", command]
        else:
            # Windows：**不能**走列表形式——list2cmdline 会把命令串里内嵌
            # 的引号转义成 \"，而 cmd 对引号又有自己的剥引号启发式，二者
            # 叠加会把命令打碎（实测 `python -c "print(1)"` 只收到半个
            # 参数直接 SyntaxError）。标准解法是原始命令行字符串
            # `cmd /s /c "整条命令"`：/s 关闭启发式，cmd 只剥掉我们亲手加
            # 的最外层引号，命令体（含内嵌引号）原样交给解释器
            preexec = None
            command = _translate_posix_to_cmd(command)
            argv = f'cmd /s /c "{command}"'
        # cwd 先夹紧再交给执行器：防调用方绕过 Guard 直呼沙箱（防御性兜底）
        safe_cwd = self._safe_cwd(cwd)
        # 环境白名单过滤：宿主密钥绝不进子进程
        env = self._build_env()
        return execute_process(
            argv, cwd=safe_cwd, env=env, timeout=timeout, preexec_fn=preexec
        )

    def _safe_cwd(self, cwd: str) -> str:
        """把调用方传入的 cwd 夹紧到仓库根内（越界一律改用仓库根）。

        Guard 在 tools 层之上已经做过一次路径校验（规格 §8.8 第 2 条）；
        本方法是沙箱层的第二次独立判定——纵深防御，防止任何调用路径
        绕过 Guard 直呼沙箱。

        Args:
            cwd: 调用方期望的工作目录（宿主路径，可能是相对路径或含
                ../ 的穿越写法）。

        Returns:
            夹紧后的绝对路径：resolve 后等于仓库根或在其内时原样返回；
            越界、解析失败、空串一律返回仓库根绝对路径（任务契约）。

        Raises:
            无（解析失败被吞掉并回落仓库根——夹紧的意义就是不信任输入）。

        Side Effects:
            无（纯计算；resolve 只做路径规范化不触盘）。

        Example:
            >>> sandbox._safe_cwd("D:/repo/../secret")  # → "D:/repo"
        """
        # 空串视为「没给」：直接回落仓库根，避免 resolve 把它解释成当前目录
        if not cwd:
            return str(self._repo_root)
        try:
            candidate = Path(cwd).resolve()
        except OSError:
            # 路径含非法字符等解析失败：无法判定边界，按越界处理回落仓库根
            return str(self._repo_root)
        # is_relative_to 同时覆盖「相等」与「在其内」两种合法情形；
        # 基于已 resolve 的双方比较，../ 穿越写法已被规范化、骗不过这里
        if candidate.is_relative_to(self._repo_root):
            return str(candidate)
        # 越界（含穿越到仓库外）：忽略传入值，强制用仓库根（任务契约）
        return str(self._repo_root)

    def _build_env(self) -> dict[str, str]:
        """从零构造子进程环境表：白名单透传 + 两个强制项。

        Args:
            无参数（读取宿主 os.environ，白名单定义在模块常量 _ENV_WHITELIST）。

        Returns:
            新构造的环境 dict（不污染 os.environ）：只含白名单键 + 强制的
            PYTHONIOENCODING=utf-8 与 PYTHONDONTWRITEBYTECODE=1。

        Raises:
            无（os.environ 读取不失败）。

        Side Effects:
            无（只读 os.environ；返回值是新 dict，调用方独享）。

        Example:
            >>> env = sandbox._build_env()
            >>> env["PYTHONIOENCODING"]
            'utf-8'
        """
        env: dict[str, str] = {}
        # 白名单逐键透传：PATH/HOME 等基础变量是子进程能跑起来的最低需求；
        # 其余宿主变量（各类 Key、代理、内网令牌）一律不进子进程
        for name in _ENV_WHITELIST:
            if name in os.environ:
                env[name] = os.environ[name]
        if os.name == "nt":
            # Windows 环境变量名大小写不敏感且实际存的是 "SystemRoot" 这类
            # 混合大小写——上面按全大写键匹配不到；用大小写无关索引补齐
            # （缺 SystemRoot 子进程可能起不来，任务契约明确要求透传）
            upper_index = {key.upper(): key for key in os.environ}
            for name in _ENV_WHITELIST:
                actual = upper_index.get(name.upper())
                if actual is not None and actual not in env:
                    env[actual] = os.environ[actual]
        # 强制项 1：统一子进程 Python IO 为 UTF-8，防 Windows 默认 gbk 编码
        # 在读写出错（任务契约要求）
        env["PYTHONIOENCODING"] = "utf-8"
        # 强制项 2：子进程不写 __pycache__，防污染被测仓库工作区（任务契约）
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env
