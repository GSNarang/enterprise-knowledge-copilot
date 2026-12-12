"""Chat model factory.

`init_chat_model` picks the integration class from the provider name, so switching
between Groq, OpenAI and Anthropic is a settings change rather than a code change.
"""

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from copilot.config import Settings


class MissingCredentialError(RuntimeError):
    pass


def provider_options(provider: str) -> dict[str, Any]:
    """Request options that differ by provider."""
    if provider == "anthropic":
        return {
            # Current Anthropic models reject sampling parameters such as temperature,
            # and think before answering; the budget covers thinking plus the answer.
            "max_tokens": 16000,
            # If a request is declined by a safety classifier, the API retries it on a
            # suitable fallback model instead of returning a refusal.
            "betas": ["server-side-fallback-2026-07-01"],
            "model_kwargs": {"fallbacks": "default"},
        }
    # Deterministic routing and grading decisions.
    return {"temperature": 0}


def build_chat_model(settings: Settings) -> BaseChatModel:
    provider = settings.llm_provider
    api_key = settings.llm_api_key()
    if api_key is None:
        raise MissingCredentialError(
            f"{provider.upper()}_API_KEY is not set (LLM_PROVIDER={provider})"
        )

    return init_chat_model(
        settings.resolved_llm_model(),
        model_provider=provider,
        api_key=api_key.get_secret_value(),
        # Retries cover rate limits (429) and transient network errors.
        max_retries=3,
        **provider_options(provider),
    )
