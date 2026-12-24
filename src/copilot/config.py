"""Application settings, read from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LLMProvider = Literal["groq", "openai", "anthropic"]

DEFAULT_MODELS: dict[str, str] = {
    "groq": "openai/gpt-oss-20b",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-opus-5-5",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Enterprise Knowledge Copilot"

    # LLM
    llm_provider: LLMProvider = "groq"
    # Empty means "use the provider's default" from DEFAULT_MODELS.
    llm_model: str = ""
    groq_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    # Retrieval
    pinecone_api_key: SecretStr | None = None
    pinecone_index_name: str = "knowledge-copilot"
    pinecone_namespace: str = "it-kb"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = Field(default=4, ge=1, le=20)

    # Web fallback
    tavily_api_key: SecretStr | None = None
    web_max_results: int = Field(default=5, ge=1, le=10)

    # Corrective loop
    max_retries: int = Field(default=1, ge=0, le=3)

    # Prompt budgets: keep requests small enough for free-tier token limits
    max_chunk_chars: int = 1500
    max_web_chars: int = 1200

    # Paused runs. Empty keeps them in memory, so they are lost on restart.
    database_url: SecretStr | None = None

    # Admin and storage
    admin_api_key: SecretStr | None = None
    audit_db_path: Path = PROJECT_ROOT / "data" / "audit.db"
    tickets_db_path: Path = PROJECT_ROOT / "data" / "tickets.db"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"

    def llm_api_key(self) -> SecretStr | None:
        return {
            "groq": self.groq_api_key,
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
        }[self.llm_provider]

    def resolved_llm_model(self) -> str:
        return self.llm_model or DEFAULT_MODELS[self.llm_provider]


@lru_cache
def get_settings() -> Settings:
    return Settings()
