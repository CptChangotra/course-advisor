"""Application configuration loaded from environment variables or .env file."""

from functools import lru_cache
from pathlib import Path
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FRONTEND_DIR = PROJECT_ROOT / "frontend"


class Settings(BaseSettings):
    """Runtime settings for Neo4j and OpenAI-compatible API access."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.openai.com/v1"
    chat_model: str = "gpt-4o-mini"
    embed_model: str = "text-embedding-3-small"
    neo4j_uri: str = "bolt://neo4j:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "changeme123"

    def has_openai_key(self) -> bool:
        """Return True when a non-empty API key is configured."""
        return bool(self.openai_api_key.get_secret_value().strip())

    def api_key_value(self) -> str:
        """Return the raw API key string for SDK initialization."""
        return self.openai_api_key.get_secret_value().strip()


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
