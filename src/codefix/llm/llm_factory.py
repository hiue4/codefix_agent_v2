"""LLM 客户端工厂（规格 §8.1）：按 settings.llm.provider 创建实现。

架构位置：本模块位于 llm/ 包装配层，上游是 AgentRunner / CLI / 测试夹具，
下游是 LangChainLLM（deepseek/openai）与 OpenAINativeLLM（openai_native）。

依赖边界：允许依赖本包内实现与 core/settings.py；禁止依赖编排层。

关键概念：
    - 「注册表模式」：provider 名 → 实现类的映射可运行时扩展
      （register_provider），新增 provider 不需要改工厂代码。
    - 「create 失败即抛」：未知 provider / 缺密钥直接抛错，由 CLI 映射为
      退出码 2——配置错误绝不静默降级。
"""

from __future__ import annotations

from codefix.core.settings import ConfigError, Settings
from codefix.llm.base_llm import BaseLLM
from codefix.llm.langchain_llm import LangChainLLM
from codefix.llm.openai_llm import OpenAINativeLLM


class LLMFactory:
    """provider 注册表 + 构造入口。

    生命周期：类级注册表进程内全局共享（provider 集合启动期固定）。
    """

    _providers: dict[str, type] = {
        "deepseek": LangChainLLM,
        "openai": LangChainLLM,
        "openai_native": OpenAINativeLLM,
    }

    @classmethod
    def register_provider(cls, name: str, provider_cls: type) -> None:
        """注册（或覆盖）一个 provider 实现。

        Args:
            name: provider 名（settings.llm.provider 的取值）。
            provider_cls: 实现类（满足 BaseLLM 协议，构造签名 (settings)）。

        Side Effects:
            就地修改类级 _providers 注册表，影响后续所有 create 调用。

        Returns:
            无（纯注册）。
        """
        cls._providers[name] = provider_cls

    @classmethod
    def create(cls, settings: Settings) -> BaseLLM:
        """按配置构造 LLM 客户端。

        Args:
            settings: 全量配置（读 llm.provider 与密钥）。

        Returns:
            满足 BaseLLM 协议的实例。

        Raises:
            ConfigError: provider 未注册。
            LLMCallError: langchain-openai 不可用且无回退。
        """
        provider = settings.llm.provider
        provider_cls = cls._providers.get(provider)
        if provider_cls is None:
            raise ConfigError(
                f"未知 LLM provider: {provider!r}，已注册: {cls.list_providers()}"
            )
        # 构造函数内部负责密钥校验（ConfigError）与依赖探测（LLMCallError）
        return provider_cls(settings)  # type: ignore[no-any-return]

    @classmethod
    def list_providers(cls) -> list[str]:
        """列出全部已注册 provider 名（CLI 帮助与排错用）。

        Args:
            无（读类级注册表）。

        Returns:
            排序后的 provider 名列表。
        """
        return sorted(cls._providers.keys())
