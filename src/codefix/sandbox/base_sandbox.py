"""沙箱抽象基座：CommandResult 结果契约 + Sandbox 抽象类 + 共享进程执行器。

架构位置：本模块是 sandbox/ 包的最底层。上游是 tools/native/ 的 run_command
与 run_tests（把命令交给 Sandbox.run）以及 create_sandbox 工厂的调用方
core/runner（组装任务依赖时构造沙箱）；下游只有标准库。本包的另外两个实现
subprocess_sandbox.py 与 docker_sandbox.py 都继承这里的 Sandbox 并复用
execute_process，使「超时杀树 + 输出截断」两条纪律全项目只有一份实现。

依赖边界：允许依赖标准库与 core/settings.py 的 SandboxSettings（仅作类型
注解出现在子类签名）；禁止依赖 tools/、store/、llm/、cli/ 等任何业务模块
——沙箱是全项目最底层的执行设施，出现反向依赖即架构破坏（规格 §16.3）。

关键概念：
    - 「超时杀树」：命令经 shell 载体执行时真正干活的命令体是 shell 的
      孙进程，只杀 shell 本体会留下孤儿继续吃 CPU / 握着输出管道。因此
      POSIX 下在 fork 后 exec 前（preexec 钩子）调用 os.setsid() 让子进程
      自成进程组长、超时后 os.killpg 整组扑杀；Windows 下用系统自带的
      taskkill /T /F 按进程树强杀。**不依赖 communicate(timeout)**——实测
      Windows 上直子进程已死而孙进程握管道时它不守时，会一直阻塞到管道
      自然关闭；守时由主线程 proc.wait(timeout) 独扛（只看进程句柄，可靠）。
    - 「读线程 + 限额保留」：stdout/stderr 各由一条守护线程边读边收，
      只保留前 _MAX_CAPTURE_BYTES 字节、超出部分读后即丢——既防大输出
      撑爆内存，又保证管道始终有人排水（停读会让子进程写管道阻塞、把
      正常命令硬拖成超时）。沙箱层最终截到 200_000 字符（MAX_OUTPUT_CHARS，
      防内存爆），工具层再按 agent.max_output_chars=8000 截断喂给 LLM；
      两级面向不同预算（内存 vs token），互不替代。
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, Any

MAX_OUTPUT_CHARS = 200_000
"""单条命令 stdout/stderr 的沙箱层截断上限（单位：字符）。来源：交付契约
「防内存爆」；约 5 万 token 量级，远大于工具层 agent.max_output_chars=8000
——那个值面向 LLM 上下文预算，本常量面向进程内存安全。"""

_MAX_CAPTURE_BYTES = MAX_OUTPUT_CHARS * 4 + 16
"""单条管道的先行字节保留上限。UTF-8 单字符最长 4 字节，保留
200_000*4+16 字节即可在任意编码密度下还原出 200_000 个字符（+16 容忍
多字节字符在边界被截断的余量）；超出部分读线程边读边丢，内存封顶约
800 KB，且管道持续有排水、子进程永不因写阻塞而假超时。"""

_READ_CHUNK_BYTES = 65536
"""读线程的单次读取块大小（单位：字节，64 KiB）。一次系统调用搬 64 KiB，
兼顾调用次数与内存粒度；pytest 这类持续小量输出也至多积压一个块。"""

_REAP_TIMEOUT_SECONDS = 5.0
"""强杀进程树之后，等待进程回收与读线程收尾的宽限上限（单位：秒）。
正常情况下树死管道闭、毫秒级完成；这个上限只兜两种罕见残余：Windows 上
个别孙进程因权限没被 taskkill 杀掉仍握管道，或进程句柄迟迟不可回收——
到点就放弃残余输出返回，绝不卡死调用方。"""

_TASKKILL_TIMEOUT_SECONDS = 5.0
"""taskkill 树杀调用的超时上限（单位：秒）。taskkill 是 Windows 系统自带
工具，正常毫秒级返回；上限只防它本身僵死拖住主线程，到点落回
proc.kill() 单进程兜底。"""


@dataclass
class CommandResult:
    """一次沙箱命令执行的结果（sandbox 包对外的核心数据契约）。

    Attributes:
        ok: 是否成功 = exit_code 为 0 且未超时（「测试即奖励」的判定源，
            run_tests 工具据此填 meta.test_ok）。
        exit_code: 退出码；进程未能启动（可执行文件不存在、cwd 非法）或
            未及回收时为 None。
        stdout: 标准输出，已截断到 MAX_OUTPUT_CHARS 字符（防内存爆）。
        stderr: 标准错误，同样截断。
        timed_out: 是否因超时被强杀；超时必失败（ok=False）。
        duration_ms: 命令墙钟耗时，单位毫秒；record 节点据此记 Step.elapsed_ms。

    生命周期：run() 返回时一次性构造，调用方只读；dataclass 的可变性仅为
    测试构造便利，运行期约定不再修改。

    并发与可变状态：纯数据对象、无锁；字段全为不可变类型，跨线程传递安全。
    """

    ok: bool
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: int


class Sandbox(ABC):
    """命令执行沙箱的抽象接口——tools 层唯一依赖的执行边界。

    职责一句话：把一条命令字符串 + 工作目录 + 超时，变成一个受限的
    CommandResult，失败永远以结果对象（而非异常）向上传递。

    关键属性：
        name: 沙箱类型名（"subprocess" / "docker"），落 trace 与日志用，
        由子类以类属性赋值。

    生命周期：由 create_sandbox 工厂按 settings.sandbox.type 构造，每个任务
    一个实例（runner._prepare_for_task）；无句柄需显式关闭，可跨命令复用。

    并发与可变状态：本类不内置锁；实现保证 run() 可顺序多次调用，跨线程
    并发调用由调用方串行化（runner 本身是单线程 invoke）。
    """

    name: str

    @abstractmethod
    def available(self) -> bool:
        """探测本沙箱当前是否可用（bool 返回，绝不抛异常）。

        工厂 create_sandbox 在 type=docker 时靠它决定「用 docker / 回退
        subprocess」；subprocess 版恒真，docker 版探测 CLI 与 daemon。

        Args:
            无参数（探测所需的一切信息在构造时已注入实例）。

        Returns:
            True=可用（可安全调用 run）；False=不可用（工厂将按
            allow_fallback 决定回退与否）。

        Raises:
            无（本方法吞掉探测期的一切异常并折算为 False——探测失败本身
            就是「不可用」的一种，抛异常反而让工厂无法优雅回退）。

        Side Effects:
            docker 实现会派生一次短生命周期的 `docker info` 探测进程。

        Example:
            >>> sandbox.available()
            True
        """

    @abstractmethod
    def run(self, command: str, *, cwd: str, timeout: int = 120) -> CommandResult:
        """执行一条命令并返回受限结果（超时强杀、输出截断）。

        Args:
            command: 完整命令字符串（可含 shell 语法，如
                "python -m pytest -q ."）；白/黑名单判定在 Guard 层完成，
                本方法不做命令审查。
            cwd: 期望的工作目录（绝对路径）。subprocess 版会把它夹紧在仓库
                根内（越界即改用仓库根）；docker 版忽略它（容器内一律
                /workspace）。
            timeout: 超时上限，单位秒，默认 120（与 settings.sandbox.
                command_timeout_seconds 的默认值一致；契约签名固定该默认）。

        Returns:
            CommandResult：ok = exit_code==0 且未超时；超时时 timed_out=True
            且 ok=False；启动失败时 exit_code=None、stderr 带原因。

        Raises:
            无（实现必须吞掉一切执行异常转 ok=False 的结果——规格 §12.2 /
            §14：工具失败转错误观察反馈反思，而不是炸掉 Run）。

        Side Effects:
            真实派生子进程执行命令（会读写仓库工作区、可能产生 __pycache__
            之外的文件变更）；阻塞调用线程至多 timeout 秒加少量回收宽限。

        Example:
            >>> result = sandbox.run("python -c 'print(1)'", cwd=repo_root)
            >>> result.ok and result.stdout.strip() == "1"
            True
        """


def truncate_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """把超长输出截断到 limit 字符，并附上截断说明尾巴。

    沙箱层统一出口：execute_process 返回前对 stdout/stderr 各调一次，
    保证任何命令（哪怕 pytest 输出 50MB）都不会把宿主内存或 LLM 上下文
    撑爆（两级截断的沙箱级，见模块 docstring）。

    Args:
        text: 原始输出文本（可能非常长）。
        limit: 截断上限，单位字符，默认 200_000（MAX_OUTPUT_CHARS）。

    Returns:
        len(text) <= limit 时原样返回；否则保留前 limit 字符并追加一行
        截断说明（含原始长度，便于排查「输出被吃了多少」）。

    Raises:
        无（纯字符串操作，不触发任何 I/O 或异常路径）。

    Side Effects:
        无（纯函数；不修改入参——str 本身也不可变）。

    Example:
        >>> truncate_output("abc", 200_000)
        'abc'
    """
    # 短输出直接放行：绝大多数命令输出远小于上限，避免无谓的字符串拼接
    if len(text) <= limit:
        return text
    # 超长时硬截断 + 说明尾巴：尾巴长度不计入 limit（上限约束的是喂给
    # 调用方的正文体量，说明行是给人看的元信息）
    return text[:limit] + f"\n...[输出已截断：原始 {len(text)} 字符，保留前 {limit} 字符]"


def _drain(stream: IO[bytes] | None, sink: list[bytes]) -> None:
    """读线程主体：把一条管道持续排水到 sink，超限部分读后即丢。

    必须保持排水的原因：管道缓冲只有 64 KiB，一旦停读，子进程的下一步
    write() 就会阻塞——大输出的正常命令会被硬拖成超时。所以读永远不停，
    内存靠「只保留前 _MAX_CAPTURE_BYTES 字节」封顶。

    Args:
        stream: Popen 打开的二进制管道读端；None（该流未捕获）时直接返回。
        sink: 输出收集列表（调用方预置的空 list）；线程向其追加字节块，
            调用方在线程 join 之后才读取——无锁竞争窗口。

    Returns:
        无返回值（None）；产出全部体现在 sink 的追加副作用上。

    Raises:
        无（读取异常吞掉——管道被强制关闭（超时杀树路径）会引发
        ValueError/OSError，此时拿到什么算什么，属预期内的截断场景）。

    Side Effects:
        阻塞本线程直至管道 EOF（写端全部关闭）；每块最多追加
        _MAX_CAPTURE_BYTES 总量内的字节到 sink。

    Example:
        >>> t = threading.Thread(target=_drain, args=(proc.stdout, sink), daemon=True)
    """
    # 未捕获的流没有排水任务（capture 只可能两路都开，此分支纯防御）
    if stream is None:
        return
    retained = 0
    # 循环读到 EOF：空块即写端全部关闭的信号，正常与杀树两条路都会走到
    while True:
        try:
            chunk = stream.read(_READ_CHUNK_BYTES)
        except (OSError, ValueError):
            # 管道被调用方强制关闭（超时放弃收尾路径）：已收内容有效，
            # 吞掉异常让线程干净退出
            return
        # EOF：写端已全部关闭（进程树死光或命令自然结束），排水结束
        if not chunk:
            return
        # 限额内保留、限额外丢弃：内存封顶 _MAX_CAPTURE_BYTES，排水不停
        if retained < _MAX_CAPTURE_BYTES:
            take = min(len(chunk), _MAX_CAPTURE_BYTES - retained)
            sink.append(chunk[:take])
            retained += take


def _terminate_tree(proc: subprocess.Popen[bytes]) -> None:
    """超时后终止子进程及其全部后代（POSIX 杀进程组 / Windows 杀进程树）。

    execute_process 的私有助手：只被超时分支调用。必须容忍「进程恰好在
    同一瞬间自己退出」的竞态，且每条杀路径都要兜底到下一条。

    Args:
        proc: 尚未回收的子进程句柄（可能已自行退出但未 wait）。

    Returns:
        无返回值（None）；副作用是目标进程树收到致命信号。

    Raises:
        无（kill 系列与 taskkill 的一切异常都被吞掉——进程已死时杀无可
        杀，属正常竞态而非错误，后续 wait/join 自会收尾）。

    Side Effects:
        POSIX：向子进程所在进程组发送 SIGKILL（整组扑杀，见模块 docstring
        「超时杀树」概念）；Windows：调用系统 taskkill /T /F 按树强杀；
        两者都失败时退化为 TerminateProcess 杀单进程本体。

    Example:
        >>> _terminate_tree(proc)  # doctest: +SKIP（需真实进程对象）
    """
    # 进程已自行退出（竞态窗口内）：杀无可杀，直接返回等 wait 回收
    if proc.poll() is not None:
        return
    # POSIX：子进程在 preexec 里已 setsid 自成进程组长，可整组扑杀——
    # 只杀 shell 本体会留下孤儿子孙进程继续占资源（规格要求的 kill 进程组）
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError):
            # 进程恰好在伸手前已退出（竞态）→ 落到下面通用 kill 兜底
            pass
    # Windows：proc.kill 只能杀进程本体、杀不掉孙进程，孙进程握着输出
    # 管道会拖垮结果回收；用系统自带 taskkill /T（含后代）/F（强制）按树杀
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=_TASKKILL_TIMEOUT_SECONDS,
                check=False,  # 部分子进程杀失败也继续，尽力而为
            )
            return
        except (OSError, subprocess.TimeoutExpired):
            # taskkill 不存在（精简版 Windows）/ 自身卡死：落到单进程 kill
            pass
    # 兜底：上述路径全部失手（或平台判断分支没接住）时至少杀掉本体；
    # 已死未回收的进程会抛 OSError，吞掉即可
    try:
        proc.kill()
    except OSError:
        # 进程已自行退出且尚未回收：杀无可杀，直接返回等 wait 收尸
        pass


def execute_process(
    argv: list[str] | str,
    *,
    cwd: str | None,
    env: dict[str, str] | None,
    timeout: int,
    preexec_fn: Callable[[], None] | None = None,
) -> CommandResult:
    """在宿主上派生子进程限时执行，失败一律转 CommandResult 而不抛异常。

    subprocess / docker 两种沙箱共享的底层执行器：超时杀树、输出截断、
    耗时统计在这里统一完成，两种实现只负责构造 argv 与环境表。守时由
    主线程 proc.wait(timeout) 独扛（只看进程句柄，两平台都可靠）；
    **刻意不用 communicate(timeout)**——实测 Windows 上直子进程已死、
    孙进程握管道时它不守时（见模块 docstring「超时杀树」概念）。

    Args:
        argv: 完整命令行，两种形态：列表（每个 token 一个元素，POSIX sh
            与 docker CLI 走这条，exec 不做引号二次解释）；或原始命令行
            字符串（**仅 Windows**——Popen 原样交给 CreateProcess，绕开
            list2cmdline 的反斜杠引号转义，cmd /s /c 靠这个保住命令体内
            嵌的引号，见 subprocess_sandbox 的 Windows 分支注释）。
        cwd: 子进程工作目录；None 表示继承当前进程目录。非法（不存在、
            无权限）时由操作系统报错，被折算为 ok=False 的结果。
        env: 子进程环境表；None 表示完整继承宿主环境（docker CLI 属此列，
            容器内不会继承宿主环境）；受限沙箱必须传白名单过滤后的表。
        timeout: 超时上限，单位秒（契约默认 120，来自 settings.sandbox.
            command_timeout_seconds 的默认值）。到点即杀整个进程树。
        preexec_fn: POSIX 专属钩子（fork 后 exec 前执行，用于 rlimit）；
            执行器会自动在其后追加 os.setsid() 以启用进程组扑杀。
            Windows 忽略此参数。

    Returns:
        CommandResult：ok = exit_code==0 且未超时；启动失败时
        exit_code=None、stderr 带原因；超时时 timed_out=True、ok=False
        （残余输出尽力回收，回收不动就放弃，见 _REAP_TIMEOUT_SECONDS）。

    Raises:
        无（本函数不向上抛任何异常——规格 §12.2 / §14 要求沙箱执行失败转
        结果对象，由调用方按 ok=False 折算成错误观察反馈 Agent 反思）。

    Side Effects:
        派生真实子进程并执行命令；超时时整树扑杀（POSIX killpg / Windows
        taskkill）；阻塞调用线程至多 timeout 秒加回收宽限；为每条命令
        起两条随命令消亡的守护读线程。

    Example:
        >>> r = execute_process(["python", "-c", "print(1)"], cwd=None, env=None, timeout=30)
        >>> r.ok and r.stdout.strip() == "1"
        True
    """
    start = time.monotonic()  # 单调钟计时：不受系统时钟回拨影响
    # 二进制模式捕获 + 自家读线程解码：文本模式的编解码由我们用
    # errors="replace" 收口，被测程序输出混入非 UTF-8 字节（如终端色码）
    # 也不炸
    popen_kwargs: dict[str, Any] = {
        "cwd": cwd,
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if os.name == "posix":
        # POSIX：包一层 preexec——先执行调用方的资源限制设置，再补
        # setsid（子进程自成进程组长，超时才可能 killpg 整组扑杀）
        def _preexec() -> None:
            """子进程 exec 前钩子：先执行调用方资源限制，再 setsid 自成进程组。

            Args:
                无参数（调用方的限制函数经外层 execute_process 的
                preexec_fn 闭包变量传入）。

            Returns:
                无（fork 后 exec 前在子进程内执行，仅设置进程组属性）。
            """
            if preexec_fn is not None:
                # 调用方限制（如 rlimit）先行：与 setsid 互不干扰
                preexec_fn()
            os.setsid()

        popen_kwargs["preexec_fn"] = _preexec
    elif preexec_fn is not None:
        # Windows 无 preexec 机制：调用方（subprocess 沙箱）传来的 rlimit
        # 只能整体跳过（规格 §12.1 的平台判断），静默降级而非报错
        pass
    try:
        proc = subprocess.Popen(argv, **popen_kwargs)
    except OSError as exc:
        # 启动期失败（可执行文件不存在 / cwd 非法）：吞掉转结果——这是
        # 「沙箱执行失败不抛异常」纪律的第一道口
        duration_ms = int((time.monotonic() - start) * 1000)
        return CommandResult(
            ok=False,
            exit_code=None,
            stdout="",
            stderr=f"[sandbox] 无法启动命令: {exc}",
            timed_out=False,
            duration_ms=duration_ms,
        )
    # 双管道各起一条守护读线程排水（见 _drain docstring：排水不能停，
    # 否则子进程写管道阻塞会把正常命令硬拖成超时）；daemon=True 保证
    # 极端情况下线程卡死也不阻塞解释器退出
    stdout_sink: list[bytes] = []
    stderr_sink: list[bytes] = []
    readers: list[threading.Thread] = []
    for stream, sink in ((proc.stdout, stdout_sink), (proc.stderr, stderr_sink)):
        reader = threading.Thread(target=_drain, args=(stream, sink), daemon=True)
        reader.start()
        readers.append(reader)
    timed_out = False
    try:
        # 主线程只等进程退出：wait(timeout) 在两平台都只看进程句柄、
        # 严格守时，这是整个超时机制的可信锚点
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # 到点强杀整树：孙进程（真正跑的 pytest 等）必须一起死，否则孤儿
        # 进程继续吃 CPU 且握着管道拖垮结果回收
        timed_out = True
        _terminate_tree(proc)
        try:
            # 杀完回收退出码；树杀失败（权限等罕见残余）时到点放弃回收，
            # 不让 run() 永久阻塞
            proc.wait(timeout=_REAP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            # 放弃回收：returncode 未知（None），残余输出交给下面的 join
            # 宽限尽力收
            pass
    # 读线程收尾：正常/树杀场景写端全闭、毫秒级 EOF；join 共享一个
    # _REAP_TIMEOUT_SECONDS 截止点（按剩余量递减），避免每条线程各白等
    # 一轮宽限；超时即放弃残余输出（守护线程随解释器退出自然消亡）
    join_deadline = time.monotonic() + _REAP_TIMEOUT_SECONDS
    for reader in readers:
        reader.join(timeout=max(0.0, join_deadline - time.monotonic()))
    # 字节→文本：errors="replace" 容忍非 UTF-8 字节，再截到字符上限
    stdout_text = b"".join(stdout_sink).decode("utf-8", errors="replace")
    stderr_text = b"".join(stderr_sink).decode("utf-8", errors="replace")
    duration_ms = int((time.monotonic() - start) * 1000)
    return CommandResult(
        # ok 的定义就是「exit_code==0 且未超时」；放弃回收时 returncode
        # 为 None，同样判失败
        ok=(not timed_out) and proc.returncode == 0,
        exit_code=proc.returncode,
        stdout=truncate_output(stdout_text),
        stderr=truncate_output(stderr_text),
        timed_out=timed_out,
        duration_ms=duration_ms,
    )
