"""Provider switching, checked offline: build each client and inspect its request settings."""

import pytest
from langchain_core.messages import HumanMessage
from pydantic import SecretStr

from copilot.config import DEFAULT_MODELS, Settings
from copilot.llm import MissingCredentialError, build_chat_model


def settings_for(provider: str, **overrides) -> Settings:
    key = SecretStr("test-key-not-real")
    return Settings(
        _env_file=None,
        llm_provider=provider,
        groq_api_key=key,
        openai_api_key=key,
        anthropic_api_key=key,
        **overrides,
    )


@pytest.mark.parametrize("provider", ["groq", "openai", "anthropic"])
def test_each_provider_builds_with_its_default_model(provider):
    model = build_chat_model(settings_for(provider))
    assert DEFAULT_MODELS[provider] in (getattr(model, "model", "") or model.model_name)


def test_explicit_model_overrides_default():
    model = build_chat_model(settings_for("anthropic", llm_model="claude-sonnet-5-5"))
    assert model.model == "claude-sonnet-5-5"


def test_anthropic_request_has_no_temperature_and_enables_fallbacks():
    model = build_chat_model(settings_for("anthropic"))
    payload = model._get_request_payload([HumanMessage(content="hi")])

    assert "temperature" not in payload
    assert payload["max_tokens"] == 16000
    assert payload["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in payload["betas"]


def test_groq_keeps_deterministic_temperature():
    # ChatGroq turns 0 into 1e-8, which Groq's API accepts; both mean "deterministic".
    assert build_chat_model(settings_for("groq")).temperature < 0.01


def test_missing_key_names_the_right_variable():
    settings = Settings(_env_file=None, llm_provider="anthropic")
    with pytest.raises(MissingCredentialError, match="ANTHROPIC_API_KEY"):
        build_chat_model(settings)
