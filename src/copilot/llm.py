"""Chat model factory.

`init_chat_model` picks the integration class from the provider name, so switching
between Groq and OpenAI is a settings change rather than a code change.
"""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from copilot.config import Settings


class MissingCredentialError(RuntimeError):
    pass


def build_chat_model(settings: Settings) -> BaseChatModel:
    api_key = settings.llm_api_key()
    if api_key is None:
        env_name = f"{settings.llm_provider.upper()}_API_KEY"
        raise MissingCredentialError(
            f"{env_name} is not set (LLM_PROVIDER={settings.llm_provider})"
        )

    return init_chat_model(
        settings.llm_model,
        model_provider=settings.llm_provider,
        api_key=api_key.get_secret_value(),
        temperature=0,
        # Retries cover free-tier 429s and transient network errors.
        max_retries=3,
    )
