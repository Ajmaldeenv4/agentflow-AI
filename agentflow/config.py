"""Application settings, read from environment variables and an optional `.env` file."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Local LLM (Ollama)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "mistral:7b-instruct"
    embed_model: str = "nomic-embed-text"
    ollama_num_ctx: int = Field(default=8192, ge=2048)
    ollama_timeout_s: float = Field(default=300.0, gt=0)

    # Validator LLM (Gemini). gemini-3.8-flash is the current stable Flash model (checked Nov 2026).
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.8-flash"

    # Storage
    chroma_path: str = "./data/chroma"
    database_url: str = "sqlite:///./data/agentflow.db"

    # Memory bus / artifact cache
    artifact_cache_enabled: bool = True
    artifact_sim_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    artifact_ttl_hours: int = Field(default=168, gt=0)

    # Validation loop
    max_corrections: int = Field(default=2, ge=0)

    # Runs
    retrieval_k: int = Field(default=6, ge=1, le=20)
    max_concurrent_runs: int = Field(default=1, ge=1)
    max_queued_runs: int = Field(default=20, ge=0)

    # Tools
    web_search_enabled: bool = False

    # API. There is no login: only these host names are served (see api/guard.py).
    allowed_hosts: list[str] = ["localhost", "127.0.0.1", "::1"]
    cors_origins: list[str] = ["http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
