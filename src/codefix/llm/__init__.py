"""llm 包：LLM 客户端抽象与工厂（规格 §8.1）。

架构位置：本包位于基础设施层，上游是 core/（Planner/Reflector/decide 节点
经 GraphDeps 调用）、memory/compressor；下游是 DeepSeek 官方 API（主）或
任意 OpenAI 兼容端点。业务代码只依赖 BaseLLM 协议与 LLMFactory。

依赖边界：允许依赖 langchain-openai / langchain-core（主实现）、openai SDK
或 httpx（回退实现）、core/types.py、core/settings.py；禁止依赖 core/graph
等编排模块（LLM 层不知道图的存在）。

关键概念：
    - 「协议而非继承」：BaseLLM 是 typing.Protocol，任何实现只要结构匹配即可
      （测试里 FakeLLM 不需要继承任何基类）。
    - 「OpenAI 兼容模式」：DeepSeek 官方 API 与 OpenAI 端点共用 ChatOpenAI
      客户端，只差 base_url 与密钥环境变量名。
"""

from codefix.llm.base_llm import BaseLLM, LLMCallError
from codefix.llm.langchain_llm import LangChainLLM
from codefix.llm.llm_factory import LLMFactory
from codefix.llm.openai_llm import OpenAINativeLLM

__all__ = [
    "BaseLLM",
    "LLMCallError",
    "LangChainLLM",
    "LLMFactory",
    "OpenAINativeLLM",
]
