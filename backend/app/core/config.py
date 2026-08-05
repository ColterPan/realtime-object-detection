"""Application configuration.

Every setting is validated at import time. A missing or malformed value crashes
the process at startup with a precise message, rather than surfacing as a
confusing failure on the first request that happens to touch it.

Settings are read from environment variables, falling back to `.env`. Real
secrets never live in the repository -- `.env.example` documents the shape.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Literal

from pydantic import Field, computed_field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_ROOT.parent

# The shipped development defaults, named so the production guard can compare
# against them exactly. Defining them here rather than inline is deliberate: an
# earlier version relied only on the substring list below, and the default
# "...change-me" (hyphen) did not match the marker "change_me" (underscore), so
# the insecure default passed the production check. A silent hole in exactly the
# control meant to prevent silent holes.
INSECURE_JWT_DEFAULT = "insecure-development-key-change-me"
INSECURE_DB_PASSWORDS = frozenset({"detection", "postgres", "password", "changeme"})

# Substring markers catch hand-edited variants the exact comparison would miss.
PLACEHOLDER_MARKERS = (
    "change_me",
    "change-me",
    "changeme",
    "generate_with",
    "your_",
    "example",
    "insecure",
    "placeholder",
)


class Settings(BaseSettings):
    """Validated application settings."""

    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- Application ----
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    api_v1_prefix: str = "/api/v1"

    # ---- Database ----
    postgres_user: str = "detection"
    # Dev-only default so `docker compose up` works with no setup. Rejected in
    # production by validate_runtime(), which is the control that actually
    # matters -- a default nobody can ship is safer than a required value
    # everyone pastes the same placeholder into.
    postgres_password: str = "detection"  # noqa: S105
    postgres_db: str = "detection"
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=15, ge=0, le=100)
    db_query_timeout_seconds: int = Field(default=10, ge=1, le=300)

    # ---- Redis ----
    redis_host: str = "localhost"
    redis_port: int = Field(default=6379, ge=1, le=65535)
    redis_db: int = Field(default=0, ge=0, le=15)
    cache_ttl_seconds: int = Field(default=86_400, ge=0)

    # ---- Model / inference ----
    model_dir: Path = REPO_ROOT / "models"
    default_model: str = "yolov8n"
    model_input_size: int = Field(default=640, ge=32, le=1920)
    default_confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    default_iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)

    # ---- Concurrency (see docs/adr/0002-bounded-concurrency.md) ----
    ort_intra_op_threads: int = Field(default=4, ge=1, le=64)
    ort_inter_op_threads: int = Field(default=1, ge=1, le=16)
    inference_max_workers: int = Field(default=2, ge=1, le=32)
    inference_max_concurrent: int = Field(default=2, ge=1, le=64)
    inference_acquire_timeout_seconds: float = Field(default=5.0, gt=0, le=120)
    inference_timeout_seconds: float = Field(default=30.0, gt=0, le=600)

    # ---- Uploads ----
    max_upload_bytes: int = Field(default=524_288_000, ge=1024)
    max_image_pixels: int = Field(default=50_000_000, ge=1)
    upload_dir: Path = BACKEND_ROOT / "data" / "uploads"
    result_dir: Path = BACKEND_ROOT / "data" / "results"

    # ---- Rate limiting ----
    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=100, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)

    # ---- CORS ----
    # Stored as a raw string: pydantic-settings parses `list[str]` fields as JSON,
    # which would reject the conventional comma-separated form. Split in
    # `cors_origin_list` instead.
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    # ---- Celery (Phase 2) ----
    # Left unset by default and DERIVED from redis_host below. Hardcoding
    # "redis://localhost:..." here meant the API container pointed its broker at
    # itself: REDIS_HOST was set correctly for the cache, but Celery kept the
    # localhost default and every video upload died with connection refused.
    # Deriving makes one setting (REDIS_HOST) configure every Redis consumer.
    celery_broker_url_override: str | None = None
    celery_result_backend_override: str | None = None
    # Separate logical databases so a cache flush cannot drop queued jobs.
    celery_broker_db: int = Field(default=1, ge=0, le=15)
    celery_result_db: int = Field(default=2, ge=0, le=15)
    video_default_skip_frames: int = Field(default=5, ge=1, le=100)

    # ---- Observability ----
    metrics_enabled: bool = True

    # ---- Auth (Phase 4) ----
    # Same rationale as postgres_password: obviously-fake default, rejected in
    # production by validate_runtime().
    jwt_secret_key: str = INSECURE_JWT_DEFAULT
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=30, ge=1)
    jwt_refresh_token_expire_days: int = Field(default=7, ge=1)

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @field_validator("cors_origins")
    @classmethod
    def reject_wildcard_origin(cls, value: str) -> str:
        """`*` cannot be combined with credentials, and hides misconfiguration."""
        if "*" in value:
            raise ValueError(
                "CORS_ORIGINS must be an explicit allowlist, not '*'. "
                "Browsers reject wildcard origins when credentials are enabled."
            )
        return value

    @field_validator("default_model")
    @classmethod
    def model_name_must_be_a_safe_filename(cls, value: str) -> str:
        """This value becomes part of a filesystem path; keep it inert.

        Blocks path traversal (`../../etc/passwd`) at the configuration boundary
        rather than relying on every later consumer to sanitise it.
        """
        if not value or not value.replace("-", "").replace("_", "").isalnum():
            raise ValueError(
                f"DEFAULT_MODEL must be alphanumeric (plus - and _), got {value!r}"
            )
        return value

    # ------------------------------------------------------------------
    # Derived values
    # ------------------------------------------------------------------

    @computed_field  # type: ignore[prop-decorator]
    @property
    def database_url(self) -> str:
        """Async SQLAlchemy DSN."""
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def sync_database_url(self) -> str:
        """Sync DSN. Alembic migrations run outside the event loop."""
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def redis_url(self) -> str:
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    @property
    def celery_broker_url(self) -> str:
        """Broker DSN, derived from REDIS_HOST unless explicitly overridden."""
        if self.celery_broker_url_override:
            return self.celery_broker_url_override
        return f"redis://{self.redis_host}:{self.redis_port}/{self.celery_broker_db}"

    @property
    def celery_result_backend(self) -> str:
        """Result backend DSN, derived from REDIS_HOST unless overridden."""
        if self.celery_result_backend_override:
            return self.celery_result_backend_override
        return f"redis://{self.redis_host}:{self.redis_port}/{self.celery_result_db}"

    @property
    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip() for origin in self.cors_origins.split(",") if origin.strip()
        ]

    @property
    def default_model_path(self) -> Path:
        return self.model_dir / f"{self.default_model}.onnx"

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    def validate_runtime(self) -> None:
        """Cross-field checks that cannot be expressed on a single field.

        Called explicitly from the application lifespan so failures surface at
        startup with the rest of the boot sequence.
        """
        if self.inference_max_workers < self.inference_max_concurrent:
            raise ValueError(
                f"INFERENCE_MAX_WORKERS ({self.inference_max_workers}) is below "
                f"INFERENCE_MAX_CONCURRENT ({self.inference_max_concurrent}). The "
                "thread pool would become the real limit and requests would queue "
                "inside the executor, invisible to the semaphore's timeout."
            )

        if self.is_production:
            secret = self.jwt_secret_key.lower()
            # Exact match first: cannot drift out of sync with the default.
            # Substring markers second: catches hand-edited variants.
            if self.jwt_secret_key == INSECURE_JWT_DEFAULT or any(
                marker in secret for marker in PLACEHOLDER_MARKERS
            ):
                raise ValueError(
                    "JWT_SECRET_KEY is still a placeholder. Generate one with: "
                    "python -c 'import secrets; print(secrets.token_urlsafe(32))'"
                )
            if len(self.jwt_secret_key) < 32:
                raise ValueError("JWT_SECRET_KEY must be at least 32 characters")

            # The dev-convenience database default must never reach production.
            if self.postgres_password.lower() in INSECURE_DB_PASSWORDS:
                raise ValueError(
                    "POSTGRES_PASSWORD is a well-known default and cannot be used "
                    "in production. Set a real value in the environment."
                )

        for directory in (self.upload_dir, self.result_dir):
            directory.mkdir(parents=True, exist_ok=True)


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton.

    Cached so repeated FastAPI dependency resolution does not re-read the
    environment. Tests clear it with `get_settings.cache_clear()`.
    """
    return Settings()
