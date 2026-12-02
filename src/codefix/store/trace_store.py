"""TraceStore：事件粒度 JSONL 轨迹的写入与回放（规格 §8.11 / §13.1）。

架构位置：本模块属于存储层（store/），上游是 core/nodes.py 的 record 节点与
core/runner.py（emit 各类事件）、cli/main.py 的 `codefix runs replay`
（replay 重建轨迹）；下游只有事件流文件
data/traces/{run_id}.events.jsonl（settings.traces_dir()，规格 §9 store 节）。
SQLite 的 runs/steps 表由同包 run_store.py 负责，两者互补：
steps 表 = 人读摘要行，.events.jsonl = 回放源（规格 §8.11 原话）。

依赖边界：允许依赖标准库（json / pathlib / threading / datetime）与
core/types.py 的 Step 模型；禁止依赖 run_store.py（职责分离：事件流与关系
表互为冗余备份，不能一处失败连坐另一处）与任何业务模块。

关键概念：
    - 「事件流」：每次 Run 一个 {run_id}.events.jsonl，每行一个独立 JSON
      事件（§13.1 格式 {"ts","run_id","seq","event","agent","data"}）。
      事件是回放的原子单位，记录节点进出 / LLM 调用 / 工具执行 / 审批 /
      报告等原子事实。
    - 「写完即关」：emit 每次都 append 模式重新打开文件、写一行、立刻
      close——不做常驻句柄，进程崩溃最多丢「正在写的那一行」，已写事件
      全部保全（规格实现要点：防崩溃丢事件）。
    - 「seq 单调计数」：每个 run 内事件序号从 0 递增，内存 dict 计数即可
      （重启进程后新 Run 从 0 重新开始；回放只按行序消费，seq 仅用于排查
      断号与乱序）。
    - 「密钥剔除」：data 里出现 "api_key" 键一律递归删除（规格 §12 第 6
      条：密钥禁止进轨迹），宁可丢字段也不泄密。
"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from codefix.core.types import Step

# 事件文件后缀：文件名 = f"{run_id}.events.jsonl"（规格 §13.1）。
_EVENTS_SUFFIX = ".events.jsonl"

# 回放时唯一消费的事件类型：tool_result 与 steps 表一行一一对应
# （规格 §13.1 表格：tool_result 的 data 必含 tool/ok 等，record 节点
# 同时把完整 Step 字段放进 data，使 replay 能无损重建）。
_EVENT_TOOL_RESULT = "tool_result"

# 需要从 data 中剔除的敏感键（小写比较，兼容 API_KEY/api_key 两种写法）。
_SECRET_KEY = "api_key"


def _now_iso() -> str:
    """生成 ISO 8601 带时区时间戳（事件行 ts 字段统一格式）。

    Args:
        无参数（时间戳取自系统当前时刻 datetime.now()）。

    Returns:
        形如 "2026-12-02T07:41:04.123456+08:00" 的字符串；astimezone()
        显式带上本地时区偏移，回放时可还原绝对时刻。
    """
    return datetime.now().astimezone().isoformat()


def _strip_secrets(data: dict[str, Any]) -> dict[str, Any]:
    """递归剔除 data 中所有 api_key 键，返回净化副本。

    Args:
        data: 事件 data 字段原始内容（可能嵌套 dict / list）。

    Returns:
        新 dict：任何层级（含嵌套 dict 与 list 内 dict）中键名小写等于
        "api_key" 的项被整键删除，其余原样保留；入参本身不被修改。

    Raises:
        无（纯函数）。

    Side Effects:
        无（不修改入参）。
    """
    # 没有嵌套结构时走快速路径：只删顶层 api_key
    if not isinstance(data, dict):
        return data
    clean: dict[str, Any] = {}
    # 遍历顶层键：敏感键直接跳过，其余键的值若还是容器则递归净化
    for key, value in data.items():
        if str(key).lower() == _SECRET_KEY:
            continue  # 敏感键整键丢弃（规格 §12.6），不写值也不写键名
        if isinstance(value, dict):
            clean[key] = _strip_secrets(value)
        elif isinstance(value, list):
            # list 里也可能藏 dict（如 tools 参数数组），逐项净化
            clean[key] = [
                _strip_secrets(item) if isinstance(item, dict) else item for item in value
            ]
        else:
            clean[key] = value
    return clean


class TraceStore:
    """事件流 JSONL 的写入器与回放器（每 Run 一个 .events.jsonl 文件）。

    关键属性：
        _dir: 事件流目录（settings.traces_dir()，构造时即创建）。
        _seq: run_id → 已发出事件数的内存计数表（seq 从 0 单调递增）。
        _seq_lock: 保护 _seq 的锁（LangGraph 回调线程与主线程可能并发 emit）。

    生命周期：由 AgentRunner 创建一次、进程内复用；无需显式关闭（每次
    emit 都是「打开→写→关」三步，不持有常驻句柄）。

    并发与可变状态：emit 线程安全（seq 计数与文件追加都在锁内完成）；
    replay 只读、可在任意时刻并发执行。
    """

    def __init__(self, traces_dir: str | Path) -> None:
        """初始化事件流目录与序号计数表。

        Args:
            traces_dir: 事件流目录（settings.traces_dir() 的返回值）。

        Returns:
            无（构造器）。

        Raises:
            OSError: 目录创建失败（磁盘不可写 / 路径被文件占用等）。

        Side Effects:
            mkdir -p 该目录（幂等；提前创建而非首次 emit 时才建，是为了把
            「目录不可写」暴露在启动阶段而非 Run 中途）。
        """
        self._dir = Path(traces_dir)
        # 启动即建目录：让权限问题在 create 阶段暴露，不拖到 Run 中途
        self._dir.mkdir(parents=True, exist_ok=True)
        self._seq: dict[str, int] = {}
        self._seq_lock = threading.Lock()

    def _path(self, run_id: str) -> Path:
        """计算一条 Run 的事件流文件路径。

        Args:
            run_id: Run 唯一 id。

        Returns:
            {traces_dir}/{run_id}.events.jsonl 的 Path 对象。

        Raises:
            无。

        Side Effects:
            无。
        """
        # run_id 由 new_id("run-") 生成（十六进制 + 连字符），无路径注入风险
        return self._dir / f"{run_id}{_EVENTS_SUFFIX}"

    def emit(self, run_id: str, event: str, data: dict, *, agent: str = "") -> None:
        """向事件流追加一个事件（record / runner 等各处的轨迹输出口）。

        data 里的 "api_key" 键（含嵌套）会被剔除后再落盘（规格 §12.6）；
        序列化失败的值由 default=str 兜底转文本，保证事件永不因不可序列化
        而丢失。

        Args:
            run_id: 所属 Run（同时决定文件名）。
            event: 事件类型（§13.1 表格中的 run_start / node_enter / llm_call /
                tool_call / tool_result / approval_request / run_end 等）。
            data: 事件负载；tool_result 事件必须携带完整 Step 字段
                （idx/state/agent/thought/tool/args/observation/ok/
                elapsed_ms/tokens）供 replay 无损重建。
            agent: 产出角色名（multiagent 模式）；单 Agent 模式为空串。

        Returns:
            无（仅追加事件行；轨迹消费走 replay，调用方不消费返回值）。

        Raises:
            OSError: 文件不可写（磁盘满 / 目录被删等——Run 中途出现属致命
                存储故障，如实上抛由上层降级，不静默吞轨迹）。

        Side Effects:
            向 {traces_dir}/{run_id}.events.jsonl 追加一行 JSON；该 run 的
            内存 seq 计数 +1。
        """
        # 净化副本：递归剔除 api_key，且不改动调用方手里的原 dict
        clean = _strip_secrets(data)
        # seq 必须与文件追加在同一锁内完成：否则并发 emit 会写出重复序号
        with self._seq_lock:
            seq = self._seq.get(run_id, 0)
            self._seq[run_id] = seq + 1
            line = json.dumps(
                {
                    "ts": _now_iso(),
                    "run_id": run_id,
                    "seq": seq,
                    "event": event,
                    "agent": agent,
                    "data": clean,
                },
                ensure_ascii=False,
                # default=str：遇到不可 JSON 化对象（Path / 异常对象等）转
                # 字符串，事件永不丢
                default=str,
            )
            # 写完即关（规格实现要点）：append 模式打开，崩溃最多丢本行
            with open(self._path(run_id), "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def replay(self, run_id: str) -> list[Step]:
        """从事件流重建一条 Run 的完整 Step 序列（只读，AC9 的实现核心）。

        只消费 tool_result 事件（与 steps 表逐行对应的轨迹步），其余事件
        （node_enter / llm_call / 审批等）用于审计不参与重建。事件文件缺失
        时返回空列表——「缺失降级读 steps 表」的判定由 CLI 层做（本模块
        不越权替调用方决定降级策略）。

        Args:
            run_id: 所属 Run。

        Returns:
            Step 列表（按事件行序，即按 seq 升序）；文件缺失或还没有任何
            tool_result 事件时为空列表。每个 Step 的 agent 字段取自事件的
            顶层 agent 字段（角色归属随事件保存，AC9 要求含角色）。

        Raises:
            无（坏行跳过：个别行损坏不应让整条轨迹不可回放——见下）。

        Side Effects:
            无（纯读）。
        """
        path = self._path(run_id)
        # 文件缺失走降级约定：返回空列表，由调用方转读 steps 表
        if not path.exists():
            return []
        steps: list[Step] = []
        # 逐行读整个事件文件（单 Run 事件量 ~ 百级，一次读入无压力）
        with open(path, encoding="utf-8") as f:
            for line in f:
                # 空行（文件尾常见）直接跳过
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    # 吞掉单行坏数据：崩溃瞬间的半行 JSON 不应废掉整个
                    # 回放（规格 §14 降级原则），跳过继续处理后续行
                    continue
                # 只重建轨迹步；其它事件类型（审计用）在此忽略
                if record.get("event") != _EVENT_TOOL_RESULT:
                    continue
                steps.append(self._step_from_event(run_id, record))
        return steps

    def _step_from_event(self, run_id: str, record: dict[str, Any]) -> Step:
        """把一个 tool_result 事件负载重建为 Step。

        Args:
            run_id: 所属 Run（仅用于坏数据时给 Step.idx 兜底与排查）。
            record: 解析后的事件 dict（顶层含 agent / data）。

        Returns:
            重建的 Step；字段缺失时按「记录节点必填字段」的默认值兜底
            （state 缺省 "record"——tool_result 事件由 record 节点发出）。

        Raises:
            无（字段级坏数据全部走默认值，保证回放永不抛错）。

        Side Effects:
            无。
        """
        data = record.get("data", {})
        # data 偶发不是 dict（历史脏事件）时按空负载处理，重建空 Step
        if not isinstance(data, dict):
            data = {}
        # agent 归属优先取事件顶层字段（§13.1 格式）；老事件存 data 里则回退
        agent = str(record.get("agent", "")) or str(data.get("agent", ""))
        # elapsed_ms 兼容 §13.1 事件表的 duration_ms 键名：两处都查
        elapsed_ms = data.get("elapsed_ms", data.get("duration_ms", 0))
        args = data.get("args", {})
        # args 必须是 dict 才能进 Step（工具参数契约）；坏数据降级空 dict
        if not isinstance(args, dict):
            args = {}
        return Step(
            idx=int(data.get("idx", 0)),
            state=str(data.get("state", "record")),
            agent=agent,
            thought=str(data.get("thought", "")),
            tool=str(data.get("tool", "")),
            args=args,
            observation=str(data.get("observation", "")),
            # ok 兼容 bool 与 0/1：bool() 统一化，缺省按成功处理与 Step 默认一致
            ok=bool(data.get("ok", True)),
            elapsed_ms=int(elapsed_ms),
            tokens=int(data.get("tokens", 0)),
        )
