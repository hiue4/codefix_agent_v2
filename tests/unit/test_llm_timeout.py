"""Unit：LLM 调用超时配置（防限流/悬死连接无限等待）。"""

from codefix.core.settings import Settings


def test_timeout_settings_default_and_configurable() -> None:
    """timeout_seconds 默认 120 且随配置生效。"""
    conf = Settings()
    assert conf.llm.timeout_seconds == 120
    conf.llm.timeout_seconds = 30
    assert conf.llm.timeout_seconds == 30


def test_langchain_llm_passes_timeout_to_sdk() -> None:
    """LangChainLLM 把超时传给 ChatOpenAI（构造期断言，不发网络请求）。"""
    from codefix.llm.langchain_llm import LangChainLLM

    conf = Settings()
    conf.llm.api_key = "sk-test-not-a-real-key"  # 构造 ChatOpenAI 只需非空
    conf.llm.timeout_seconds = 45
    llm = LangChainLLM(conf)
    # ChatOpenAI 的超时字段（langchain-openai 以 timeout/request_timeout 双名暴露）
    model_timeout = getattr(llm._model, "timeout", None) or getattr(
        llm._model, "request_timeout", None
    )
    assert model_timeout == 45
    # SDK 自带重试关闭：重试语义统一由调用层 chat_with_retry 持有
    assert getattr(llm._model, "max_retries", None) == 0


def test_native_llm_timeout_from_settings() -> None:
    """openai_native 回退实现同样读配置超时。"""
    from codefix.llm.openai_llm import OpenAINativeLLM

    conf = Settings()
    conf.llm.api_key = "sk-test-not-a-real-key"
    conf.llm.timeout_seconds = 77
    llm = OpenAINativeLLM(conf)
    assert llm._timeout_seconds == 77
