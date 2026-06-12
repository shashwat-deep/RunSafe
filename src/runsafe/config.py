"""Application configuration.

All runtime configuration enters through :class:`Settings`, validated at
startup from environment variables (prefix ``RUNSAFE_``) or an ``.env`` file.
Modules must never read ``os.environ`` directly.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RUNSAFE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "test", "production"] = "development"

    # --- API ---
    api_v1_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(
        default_factory=list,
        description="Explicit list of allowed browser origins. Never use '*' in production.",
    )
    rate_limit: str = "60/minute"
    docs_enabled: bool = True

    # --- Persistence ---
    database_url: str = "sqlite:///./run_safe.db"
    db_echo: bool = False

    # --- ML artifacts ---
    model_dir: Path = Path("models")
    n1_training_interval: int = Field(
        default=5, ge=1, description="Fine-tune the personalized model every N logs."
    )

    # --- Caching ---
    redis_url: str | None = None
    cache_ttl_seconds: int = Field(default=60, ge=0)

    # --- Observability ---
    log_dir: Path = Path("logs")
    log_level: str = "INFO"
    sentry_dsn: str | None = None

    # --- Domain ---
    acwr_threshold: float = Field(default=1.5, gt=0)

    @field_validator("cors_origins")
    @classmethod
    def _no_wildcard_origin(cls, origins: list[str]) -> list[str]:
        if "*" in origins:
            msg = (
                "RUNSAFE_CORS_ORIGINS must list explicit origins; '*' is rejected "
                "because the API allows credentialed requests."
            )
            raise ValueError(msg)
        return origins

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings singleton (cached)."""
    return Settings()
