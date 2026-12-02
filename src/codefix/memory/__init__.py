"""memory 包出口：短期工作记忆 / 情节记忆 / 上下文压缩（规格 §8.5）。

架构位置：本包属于 memory/ 记忆层（规格 §4.1 分层图的 Memory 一格）。上游是
core/ 的节点实现与提示词组装处（WorkingMemory 存运行态、ContextCompressor
压缩历史）；下游依赖 core/types.py、core/settings.py 与 llm/base_llm 协议。
EpisodicMemory 按规格 §8.5 实现说明**不接入主流程**，独立可用（测试/离线查询）。

依赖边界：包内模块仅依赖标准库 + core/ 契约层 + llm 协议；禁止依赖 store/
（EpisodicMemory 自建 episodes 表）与任何向量/embedding 库（规格 §1.3 无
RAG 红线——「相似检索」只允许 SQL 关键词结构匹配）。

关键概念：
    - 「三层记忆分工」：WorkingMemory 管「本轮 Run 正在用什么」（进程内、
      Run 结束即丢）；EpisodicMemory 管「以前类似任务怎么收场的」（SQLite、
      跨 Run）；ContextCompressor 管「历史太长怎么办」（LLM 摘要 + 规则
      回退）。三者职责互斥，不互相 import。
    - 「无 RAG 红线同样覆盖记忆层」：检索历史经验只做 SQL LIKE 关键词
      结构匹配；任何 embedding/向量相似度计算都不得出现（规格 §1.3）。
"""

from codefix.memory.compressor import ContextCompressor
from codefix.memory.episodic import EpisodicMemory
from codefix.memory.working import WorkingMemory

__all__ = [
    "ContextCompressor",
    "EpisodicMemory",
    "WorkingMemory",
]
