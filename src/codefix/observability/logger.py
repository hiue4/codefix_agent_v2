"""结构化日志（stderr）与事件式输出（规格 §13.2）。

架构位置：本模块属于可观测层（observability/），是全项目日志的统一入口，
上游是所有会打日志的模块（core/、tools/、store/、cli/ 等——它们一律
`from codefix.observability import get_logger` 取 logger）；下游只有进程
的 stderr 流（规格 §13.2：日志写 stderr，stdout 留给 CLI 的运行结果与
rich 表格，两条流严格分流，管道重定向时互不污染）。

依赖边界：允许依赖标准库 logging / json / sys；禁止依赖本项目任何其它
模块（日志层必须处于依赖链最底端，否则会造成「A 打日志→引 B→B 又打
日志」的环形依赖）。

关键概念：
    - 「stderr 分流」：logging 默认 handler 写 stderr 本不稀奇，这里要害
      在于**禁止**任何业务代码用 print 打日志——stdout 是 CLI 与用户之间
      的结果协议通道（可被 shell 管道消费），混入日志会破坏该协议。
    - 「handler 去重」：logging.getLogger(name) 按 name 全局缓存，若每次
      get_logger 都 addHandler，同名 logger 会重复叠加 handler，一条日志
      打 N 遍；因此以「logger 是否已有本模块登记的 handler」为判据只挂一次。
    - 「log_event 结构化」：把键值数据拼成 `key=value` 行写入日志，value
      一律 JSON 序列化（含引号与转义），grep/awk 可靠、无空格歧义。
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

# 统一日志格式（规格 §13.2）：[时间] 名字 级别 消息。
_FMT = "[%(asctime)s] %(name)s %(levelname)s %(message)s"

# handler 登记属性名：给已配置的 handler 打上本模块标记，用于去重判据。
_OWNER_ATTR = "_codefix_handler"

# 需要从 log_event 数据中剔除的敏感键（小写比较，兼容 API_KEY/api_key）。
# 规格 §12 第 6 条：密钥禁止写日志——与 trace_store 的净化规则同源。
_SECRET_KEY = "api_key"


def get_logger(name: str) -> logging.Logger:
    """取一个配置好的标准库 logger（stderr 输出、无重复 handler）。

    Args:
        name: logger 名字，惯例传 `__name__`（如 "codefix.store.run_store"），
            名字会出现在每行日志中，用于 grep 过滤与级别控制。

    Returns:
        logging.Logger 实例：级别 NOTSET（跟随根 logger，默认 WARNING；
            CLI 启动时可对根或具体名字 setLevel(DEBUG) 放开）；handler
            唯一且写 stderr；propagate=False 防止根 logger 再挂一份 handler
            造成同一条日志双写。

    Raises:
        无。

    Side Effects:
        首次为该 name 调用时：创建 StreamHandler(stderr)、设置格式、挂在
        logger 上并置 propagate=False；重复调用同一 name 无副作用（幂等）。
    """
    logger = logging.getLogger(name)
    # 已带本模块标记的 handler 存在则不再挂：logging.getLogger 按 name
    # 全局缓存，幂等是防「一条日志打 N 遍」的硬要求
    if any(getattr(h, _OWNER_ATTR, False) for h in logger.handlers):
        return logger
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_FMT))
    # 打上本模块标记：下次 get_logger 据此识别「已配置」，跳过重复挂载
    setattr(handler, _OWNER_ATTR, True)
    logger.addHandler(handler)
    # 不向根 logger 冒泡：根若也有 handler 会对同一条日志二次输出
    logger.propagate = False
    return logger


def _render(value: Any) -> str:
    """把任意值渲染为 JSON 安全的字符串（log_event 的 value 序列化器）。

    Args:
        value: 任意类型的值（str / int / dict / Path / 异常对象……）。

    Returns:
        JSON 文本：字符串带引号（空格与特殊字符被转义，消除 `key=value`
        拼接的切分歧义）；不可 JSON 化的对象经 default=str 转文本，永不抛错。
    """
    # ensure_ascii=False 保留中文可读；default=str 兜底 Path/异常等杂类型
    return json.dumps(value, ensure_ascii=False, default=str)


def _strip_secrets(data: dict[str, Any]) -> dict[str, Any]:
    """剔除 data 中所有 api_key 键（含嵌套），返回净化副本。

    与 store/trace_store.py 的同名逻辑同源但独立维护：日志层禁止 import
        store/（依赖方向单向：业务→日志），小函数重复优于引入耦合。

    Args:
        data: log_event 收到的关键字参数原字典。

    Returns:
        新 dict：键名小写等于 "api_key" 的项（任意嵌套层级）被整键删除；
        入参不被修改。

    Raises:
        无。

    Side Effects:
        无。
    """
    clean: dict[str, Any] = {}
    # 遍历顶层键：敏感键整键丢弃；容器值递归净化，标量原样保留
    for key, value in data.items():
        if str(key).lower() == _SECRET_KEY:
            continue  # 规格第 12 第 6 条：密钥连键名带值一律不进日志
        if isinstance(value, dict):
            clean[key] = _strip_secrets(value)
        elif isinstance(value, list):
            # list 内可能藏 dict（如逐条参数记录），逐项净化
            clean[key] = [
                _strip_secrets(item) if isinstance(item, dict) else item for item in value
            ]
        else:
            clean[key] = value
    return clean


def log_event(logger: logging.Logger, event: str, **data: Any) -> None:
    """以结构化 `event key=value` 行输出一条事件日志（INFO 级）。

    与 get_logger 配套构成「文本日志 + 键值事件」双层可观测性：普通日志
    记流程叙述，log_event 记机器可 grep 的事实（如
    `tool_result tool=run_tests ok=True elapsed_ms=1200`）。

    Args:
        logger: get_logger 取得的 logger（写 stderr）。
        event: 事件名（习惯与 §13.1 事件流同名：llm_call / tool_result /
            run_end……便于日志与事件流交叉比对）。
        **data: 任意键值负载；value 经 _render JSON 化后拼接。出现
            api_key 键（含嵌套）会被剔除——密钥永不落日志（规格 §12.6）。

    Returns:
        无（写日志无返回值）。

    Raises:
        无（_render 对不可序列化值走 default=str，本函数不抛错——
        「打日志本身失败」不应反过来打断业务流程）。

    Side Effects:
        向 logger 的 stderr handler 输出一行 INFO 日志。
    """
    # 先净化再渲染：密钥在任何渲染路径上都到不了输出流
    clean = _strip_secrets(data)
    # 无键值时只输出事件名，避免行尾悬挂空格
    if not clean:
        logger.info("%s", event)
        return
    # 每对 key=value 用空格拼接；value 已 JSON 化所以切分无歧义
    parts = [f"{key}={_render(value)}" for key, value in clean.items()]
    # %s 惰性格式化：消息串与日志级别统一由 logging 层渲染
    logger.info("%s %s", event, " ".join(parts))
