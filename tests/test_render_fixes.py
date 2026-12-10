"""Regression tests for the Render RAG failures.

Bug: on Render, /analyze failed with 503 llm_unavailable when the frontend
forwarded the main provider's key as the RAG key. The web frontend falls
back to the main key when no RAG key is configured, so an Anthropic key
(sk-ant-...) was sent to the OpenAI small model (gpt-4o-mini) and the
planning call failed with 401 — killing the whole analysis.

Fix: Settings.get_api_key() now rejects a key whose prefix clearly belongs
to another provider, and LLMClient.small_json() falls back to the
deterministic mock planner instead of raising when the small model fails.
"""

from app.config import Settings
from app.llm import LLMClient


def test_anthropic_key_is_not_used_for_openai_small_tier():
    settings = Settings(
        llm_provider="anthropic",
        anthropic_api_key="sk-ant-test123",
        rag_llm_provider="openai",
        rag_llm_api_key="sk-ant-test123",  # frontend fallback: main key reused
        model_small="gpt-4o-mini",
        mock_llm=False,
    )
    assert settings.get_api_key("small") == ""
    assert settings.is_provider_ready("small") is False
    # Main tier is unaffected: the Anthropic key is valid there.
    assert settings.get_api_key("main") == "sk-ant-test123"
    assert settings.is_provider_ready("main") is True


def test_openai_key_is_not_used_for_anthropic_main_tier():
    settings = Settings(
        llm_provider="anthropic",
        anthropic_api_key="sk-openai-style-key",
        mock_llm=False,
    )
    assert settings.get_api_key("main") == ""
    assert settings.is_provider_ready("main") is False


def test_matching_keys_are_accepted():
    settings = Settings(
        llm_provider="anthropic",
        anthropic_api_key="sk-ant-test123",
        rag_llm_provider="openai",
        rag_llm_api_key="sk-openai-test123",
        model_small="gpt-4o-mini",
        mock_llm=False,
    )
    assert settings.get_api_key("main") == "sk-ant-test123"
    assert settings.get_api_key("small") == "sk-openai-test123"


def test_small_json_falls_back_to_mock_when_small_model_fails(monkeypatch):
    settings = Settings(
        llm_provider="anthropic",
        anthropic_api_key="sk-ant-test123",
        rag_llm_provider="openai",
        rag_llm_api_key="sk-openai-test123",
        model_small="gpt-4o-mini",
        mock_llm=False,
    )
    client = LLMClient(settings=settings)

    def _boom(*args, **kwargs):
        from app.llm import LLMUnavailableError

        raise LLMUnavailableError("LLM API error (401)")

    monkeypatch.setattr(client, "_call_json", _boom)
    result = client.small_json("planner", "non-compete clause")
    assert isinstance(result, dict)
    assert result.get("queries")
