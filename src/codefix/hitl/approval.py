"""HITL（Human-in-the-Loop）人工审批门——危险工具执行前的确认机制。

架构位置：上游是 core/nodes 的 approval 节点（同步问 Gate）与 core/runner
（捕获 LangGraph `__interrupt__` 后调 Gate 决策）；下游只依赖 core/types.py
的 ApprovalRequest 与标准库。Streamlit 审批页不直接调用本模块——它写回
approvals 表，StoreGate 经 resolver 回调感知到决策。

依赖边界：允许依赖 core/types.py 与标准库；**禁止依赖 store/**（StoreGate
只收 runner 注入的 resolver 回调，由回调内部查 RunStore——规避 hitl→store
的依赖，防住 store/hitl 之间的循环引用）；禁止依赖 LangGraph（桥接适配器
只做 dict / bool 的纯数据转换，框架耦合留给 runner）。

关键概念：
    - 「审批门（Gate）」：request() 把一单 ApprovalRequest 折算为一个 bool
      （True=批准）。Gate 只做决策；决策结果的**落库**（approvals 表）由
      runner / approval 节点负责——Gate 保持纯决策职责，便于单测与替换。
    - 「interrupt 桥接」：LangGraph 的 interrupt(payload) 会挂起图执行并把
      控制权交还调用方（状态由 Checkpointer 持久化），人工决策后以
      Command(resume=value) 从同一位置恢复。LangGraphApprovalAdapter 负责
      两端格式转换：构造挂起载荷 dict + 把 resume 值解析回 bool。
    - 「默认拒绝」：一切异常路径（stdin EOF / Ctrl+C / 轮询超时 / 无法识别
      的 resume 值）都返回 False——审批语境下宁可少执行也不误执行。
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from codefix.core.types import ApprovalRequest

logger = logging.getLogger(__name__)
"""本模块的结构化日志出口（警告走 stderr，规格 §13.2）；先用标准 logging
保证零依赖，observability/logger.py 落地后可统一接管 handler。"""


class ApprovalGate(ABC):
    """人工审批门的抽象接口：危险工具执行前的唯一决策出口。

    职责一句话：把一单 ApprovalRequest 折算为一个 bool（True=批准执行）。

    关键属性：无实例属性；约定 request() 为纯决策——审批结果的落库
    （approvals 表，规格 §8.11）由 runner / approval 节点负责，Gate 不碰
    存储，也不发事件。

    生命周期：由 AgentRunner.create 按 --approve / settings.agent.approval
    选定一个实现（auto→AutoApproveGate、manual→CLIPromptGate / StoreGate），
    整个 Run 复用同一实例。

    并发与可变状态：实现应保持无状态或仅只读状态；request() 可能长时间
    阻塞（StoreGate 轮询等待），调用方（单线程 invoke 的 runner）天然串行。
    """

    @abstractmethod
    def request(self, req: ApprovalRequest) -> bool:
        """对一单审批请求做出决策（True=批准，False=拒绝）。

        Args:
            req: 审批请求单（run_id / step_idx / tool / args）。Gate 只读
                它做决策展示或回调定位；不修改、不落库。

        Returns:
            bool：True=批准执行该工具调用；False=拒绝（调用方据此写
            [ERROR] 观察并走 record 分支，规格 §8.9）。

        Raises:
            无（实现约定吞掉一切异常折算为 False——「默认拒绝」纪律；
            无人应答的场景宁可拒绝也不炸掉 Run）。

        Side Effects:
            视实现而定：CLIPromptGate 读写终端 stdin/stdout；StoreGate
            阻塞轮询；AutoApproveGate 无副作用。

        Example:
            >>> gate.request(ApprovalRequest(run_id="run-1", step_idx=0, tool="write_file"))
            False
        """


class AutoApproveGate(ApprovalGate):
    """自动批准门（--approve auto / settings.agent.approval=auto）。

    职责一句话：恒返回 True，全流程零停顿——auto 模式下审批只留痕不设卡，
    安全拦截完全交给 Guard（含 auto 模式写测试文件直接 DENY，规格 §8.8）。

    关键属性：无实例属性、无类配置。

    生命周期：由 AgentRunner.create 在 auto 模式下构造，Run 全程复用。

    并发与可变状态：纯函数式无状态，线程安全。
    """

    def request(self, req: ApprovalRequest) -> bool:
        """恒批准（auto 模式的语义就是全部放行）。

        Args:
            req: 审批请求单；本实现不读它的内容（放行与请求内容无关），
                参数仅为对齐接口签名。

        Returns:
            恒 True。

        Raises:
            无（无可失败的操作）。

        Side Effects:
            无。

        Example:
            >>> AutoApproveGate().request(req)
            True
        """
        # 恒 True：auto 模式下危险命令的拦截由 Guard 黑名单兜底，
        # 本 Gate 的存在只是让 runner 的调用代码对所有模式同构
        return True


class CLIPromptGate(ApprovalGate):
    """终端交互审批门（--approve manual 的 CLI 形态）。

    职责一句话：把审批请求打印到终端，等人在 stdin 敲 [y/N]，y/yes 才批准。

    关键属性：无实例属性；终端流直接用内建 input/print，不持有可关资源。

    生命周期：由 AgentRunner.create 在 manual + CLI 场景下构造，Run 全程
    复用；进程退出即丢弃。

    并发与可变状态：无状态、线程安全；但阻塞 stdin——同一时刻只能有一
    个审批提示在场（runner 单线程天然满足）。
    """

    def request(self, req: ApprovalRequest) -> bool:
        """终端展示请求并等待 [y/N] 输入；EOF / Ctrl+C 一律拒绝。

        Args:
            req: 审批请求单。工具名与参数全文展示给人看，让人有依据再
                决策；参数经 JSON 序列化（default=str 兜底不可序列化对象）。

        Returns:
            输入 y / yes（大小写不敏感）→ True；其余一切输入（含直接回车
            的空输入）→ False；stdin 关闭（EOF）或 Ctrl+C（KeyboardInterrupt）
            → False（任务契约：EOF/中断默认拒绝）。

        Raises:
            无（EOFError / KeyboardInterrupt 被捕获折算为 False——默认拒绝）。

        Side Effects:
            写终端 stdout（提示文本，flush 保证 input 阻塞前可见）；
            读终端 stdin 一行（阻塞直至回车）。

        Example:
            >>> CLIPromptGate().request(req)  # 交互场景：人敲 "y" 后返回 True
            True
        """
        # 提示写 stdout 而非 stderr：这是交互层的展示内容，不是日志
        # （规格 §13.2 的「日志走 stderr、stdout 留给 CLI 结果」不适用于
        # 面向人的实时提示）；flush 立即可见——后面 input() 会阻塞
        print(
            f"[审批请求] run={req.run_id} step={req.step_idx} 工具={req.tool}",
            flush=True,
        )
        # args 可能含 Path 等不可直接 JSON 化的对象，default=str 兜底
        print(
            f"  参数: {json.dumps(req.args, ensure_ascii=False, default=str)}",
            flush=True,
        )
        try:
            answer = input("[y/N] 是否批准执行以上操作？").strip().lower()
        except (EOFError, KeyboardInterrupt):
            # stdin 关闭（管道 / Ctrl+D）或 Ctrl+C：无人应答按拒绝处理
            return False
        # 只认 y / yes：空输入（直接回车）与其它一切输入都默认拒绝
        return answer in ("y", "yes")


class StoreGate(ApprovalGate):
    """落库轮询审批门：等待外部（Streamlit 审批页）把决策写回 approvals 表。

    职责一句话：request() 阻塞轮询 runner 注入的 resolver 回调，直到人工
    在别处（Dashboard 的 Approvals 页）点批准 / 拒绝，或超时默认拒绝。

    关键属性（含单位与默认值）：
        _resolver: Callable[[ApprovalRequest], bool | None]，由 runner 传入，
            内部查 RunStore 的 approvals 表。三态返回：True=已批准 /
            False=已拒绝 / None=尚未决策。本模块因此**不 import store/**
            ——由 runner 侧闭包消除 hitl↔store 的循环依赖。
        _poll_interval_seconds: 轮询间隔，单位秒，默认 2.0（来源：任务
            实现要点；2 秒对人「点下去很快有反应」的体验足够）。
        _timeout_seconds: 等待上限，单位秒，默认 600.0（= 10 分钟，来源：
            任务实现要点）；超时默认拒绝。

    生命周期：runner 在构造/使用本 Gate 前须已 create_approval 落库
    （PENDING 单据在表里，Streamlit 才有东西可点）；本类只负责轮询
    resolve 状态；Run 结束时随 runner 一起丢弃。

    并发与可变状态：request() 阻塞至多 _timeout_seconds；无可变共享状态；
    deadline 基于 time.monotonic，不受系统时钟回拨影响。
    """

    def __init__(
        self,
        resolver: Callable[[ApprovalRequest], bool | None],
        *,
        poll_interval_seconds: float = 2.0,
        timeout_seconds: float = 600.0,
    ) -> None:
        """注入 resolver 回调与轮询节奏参数。

        Args:
            resolver: 决策查询回调（runner 传入，内部查 RunStore approvals
                表）。必须支持三态：True=批准、False=拒绝、None=尚未决策
                （继续等）。回调抛异常被视为瞬时故障，不中断轮询。
            poll_interval_seconds: 轮询间隔，单位秒，默认 2.0；必须 > 0。
            timeout_seconds: 等待上限，单位秒，默认 600.0；到点返回 False
                （默认拒绝）；必须 > 0。

        Returns:
            无返回值（构造器）。

        Raises:
            ValueError: 轮询节奏参数非正数（间隔 / 上限必须为正秒数——
                非正值会让轮询死循环或形同立即超时，属调用方程序错误，
                应在构造期暴露而非运行期挂死）。

        Side Effects:
            仅写实例属性；不触库、不派生线程（轮询发生在 request() 里）。

        Example:
            >>> gate = StoreGate(lambda req: True)  # demo resolver 恒批准
        """
        # 非正间隔会让 time.sleep 卡死或空转烧 CPU：属程序错误，构造期即抛
        if poll_interval_seconds <= 0:
            raise ValueError(f"poll_interval_seconds 必须为正数，实际 {poll_interval_seconds}")
        # 非正上限形同「立即超时」，与调用方意图必然相悖：同样构造期即抛
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds 必须为正数，实际 {timeout_seconds}")
        self._resolver = resolver
        self._poll_interval_seconds = poll_interval_seconds
        self._timeout_seconds = timeout_seconds

    def request(self, req: ApprovalRequest) -> bool:
        """轮询等待外部决策；等到即返回该决策，超时返回 False（默认拒绝）。

        Args:
            req: 审批请求单。原样传给 resolver 定位 approvals 表中对应的
                (run_id, step_idx) 行；本方法不修改它。

        Returns:
            resolver 首个非 None 结果（True=批准 / False=拒绝）；
            等满 _timeout_seconds（默认 600 秒）仍未决策 → False（任务
            契约：超时默认拒绝，宁可不执行也不无限挂死 Run）。

        Raises:
            无（resolver 的异常被吞掉记警告后继续轮询——单次查库失败
            只代表瞬时故障，不代表人工已决策，打断等待反而造成误拒）。

        Side Effects:
            阻塞调用线程至多 _timeout_seconds；期间反复调用 resolver
            （每次触发 runner 侧的一次 SQLite 查询）。

        Example:
            >>> gate = StoreGate(resolver, timeout_seconds=0.001)
            >>> gate.request(req)  # resolver 恒 None 时：超时拒绝
            False
        """
        # deadline 用单调钟：等待期间跨越 NTP 校时 / 手动改时钟也不会错判
        deadline = time.monotonic() + self._timeout_seconds
        while True:
            try:
                decision = self._resolver(req)
            except Exception:
                # 轮询查库的瞬时异常（如 SQLite 忙锁）：吞掉记警告继续等；
                # exc_info=True 让警告日志带栈回溯，便于排查坏 resolver
                logger.warning("StoreGate 轮询 resolver 抛异常，继续等待", exc_info=True)
                decision = None
            # 三态回调：True=批准 False=拒绝 None=尚未决策；前两者立即返回
            if decision is not None:
                return decision
            # 先判截止再睡：避免最后一轮白睡一个间隔才超时返回
            if time.monotonic() >= deadline:
                # 超时默认拒绝（任务契约）：宁可拒绝也不无限等待挂死 Run
                return False
            time.sleep(self._poll_interval_seconds)


class LangGraphApprovalAdapter:
    """LangGraph interrupt 审批桥接：挂起载荷构造 + resume 值解析。

    职责一句话：在「LangGraph interrupt 机制」与「本项目的 bool 审批决策」
    之间做纯格式转换，不含任何 I/O、不依赖 LangGraph 本身。

    关键属性：无实例属性、无配置——转换规则是规格 §8.9 的固定契约。

    生命周期：由 runner 构造一次、全局复用；纯函数式，用坏即换。

    并发与可变状态：无状态，线程安全；所有方法都是纯转换。
    """

    def build_interrupt_payload(self, req: ApprovalRequest) -> dict[str, Any]:
        """把审批请求转成 approval 节点 interrupt(payload) 的挂起载荷。

        Args:
            req: 审批请求单（runner 捕获 guard 的 NEED_APPROVAL 后构造）。

        Returns:
            挂起载荷 dict：run_id / step_idx（机读——CLI 与 Streamlit 据此
            定位 approvals 表的对应行）、tool / args（人读——展示将执行
            什么）、question（人读——一句话决策提示）。LangGraph 会把
            该 dict 原样放进 `__interrupt__` 交给调用方。

        Raises:
            无（纯 dict 构造）。

        Side Effects:
            无（不落库——approvals 单据的 create 由 runner 完成，规格 §8.9
            明确「审批结果落库由 runner/节点做」，本类只管格式）。

        Example:
            >>> LangGraphApprovalAdapter().build_interrupt_payload(req)["tool"]
            'write_file'
        """
        # 载荷同时服务两类读者：人（CLI/Streamlit 展示 tool+args+question）
        # 与程序（run_id+step_idx 定位 approvals 表行），一个 dict 全带上
        return {
            "run_id": req.run_id,
            "step_idx": req.step_idx,
            "tool": req.tool,
            "args": req.args,
            "question": f"是否批准执行工具 {req.tool}？",
        }

    def parse_resume(self, value: Any) -> bool:
        """把 Command(resume=value) 携带的人工决策解析为批准与否。

        Args:
            value: LangGraph resume 值，来源不可控（CLI 参数、Streamlit
                写回、测试代码都可能塞任意类型）——因此按白名单解析而非
                信任类型。

        Returns:
            value 为布尔 True、或字符串 "approved" / "yes"（大小写不敏感、
            容忍首尾空白）→ True；其余一切（False、"no"、"true"、None、
            数字……）→ False（规格 §8.9 的解析契约 + 默认拒绝纪律）。

        Raises:
            无（白名单外的输入一律折算 False，不做任何会抛错的转换）。

        Side Effects:
            无（纯转换；决策的落库同样由 runner 负责）。

        Example:
            >>> adapter = LangGraphApprovalAdapter()
            >>> adapter.parse_resume("approved"), adapter.parse_resume(True)
            (True, True)
            >>> adapter.parse_resume("no")
            False
        """
        # 布尔 True 直接通过；用 is 判定而非 == ——避免 1 == True、
        # "yes" == True 之类的数值/类型误判
        if value is True:
            return True
        # 字符串仅认 approved / yes 两个白名单词（规格 §8.9）；
        # strip+lower 容忍 " YES " 这类人手输入的常见写法
        if isinstance(value, str) and value.strip().lower() in ("approved", "yes"):
            return True
        # 其余一切按拒绝处理："true"/1 等似是而非的值也不开绿灯——
        # 审批语境默认拒绝，宁可多一道人工重试
        return False
