"""Tests for configuration validation.

Several of these are security controls, not preference checks. The production
guards in particular exist because the failure mode is silent: a service that
boots happily with a placeholder signing key looks identical to a correct one
until someone forges a token.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticValidationError

from app.core.config import Settings


def build(**overrides: object) -> Settings:
    return Settings(**overrides)  # type: ignore[arg-type]


class TestDerivedValues:
    def test_database_url_is_the_async_dsn(self) -> None:
        settings = build(
            postgres_user="u",
            postgres_password="p",
            postgres_host="db",
            postgres_port=5433,
            postgres_db="d",
        )
        assert settings.database_url == "postgresql+asyncpg://u:p@db:5433/d"

    def test_redis_url_includes_the_db_index(self) -> None:
        assert build(redis_host="r", redis_port=6380, redis_db=3).redis_url == (
            "redis://r:6380/3"
        )

    def test_cors_origins_are_split_and_stripped(self) -> None:
        settings = build(cors_origins=" http://a.com , http://b.com ,, ")
        assert settings.cors_origin_list == ["http://a.com", "http://b.com"]

    def test_model_path_is_derived_from_name(self) -> None:
        assert build(default_model="yolov8s").default_model_path.name == "yolov8s.onnx"


class TestFieldValidation:
    def test_rejects_wildcard_cors_origin(self) -> None:
        """`*` with credentials is rejected by browsers anyway, and it hides
        misconfiguration behind something that appears to work locally."""
        with pytest.raises(PydanticValidationError, match="explicit allowlist"):
            build(cors_origins="*")

    @pytest.mark.parametrize(
        "name", ["../../../etc/passwd", "model/../secret", "a b", "model;rm -rf", ""]
    )
    def test_rejects_unsafe_model_names(self, name: str) -> None:
        """The model name becomes part of a filesystem path.

        Blocked at the configuration boundary so no downstream consumer has to
        remember to sanitise it.
        """
        with pytest.raises(PydanticValidationError):
            build(default_model=name)

    @pytest.mark.parametrize("name", ["yolov8n", "yolov8-s", "my_model", "rtdetr2"])
    def test_accepts_safe_model_names(self, name: str) -> None:
        assert build(default_model=name).default_model == name

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("default_confidence_threshold", 1.5),
            ("default_confidence_threshold", -0.1),
            ("default_iou_threshold", 2.0),
            ("postgres_port", 70000),
            ("inference_max_concurrent", 0),
            ("inference_acquire_timeout_seconds", 0),
            ("model_input_size", 16),
        ],
    )
    def test_rejects_out_of_range_values(self, field: str, value: object) -> None:
        with pytest.raises(PydanticValidationError):
            build(**{field: value})

    def test_rejects_unknown_environment(self) -> None:
        with pytest.raises(PydanticValidationError):
            build(app_env="staging")


class TestRuntimeValidation:
    def test_accepts_a_sane_development_config(self, tmp_path) -> None:
        settings = build(
            upload_dir=tmp_path / "up",
            result_dir=tmp_path / "res",
            inference_max_workers=2,
            inference_max_concurrent=2,
        )
        settings.validate_runtime()

    def test_creates_missing_storage_directories(self, tmp_path) -> None:
        upload = tmp_path / "nested" / "uploads"
        build(upload_dir=upload, result_dir=tmp_path / "r").validate_runtime()
        assert upload.is_dir()

    def test_rejects_a_worker_pool_smaller_than_the_semaphore(self, tmp_path) -> None:
        """Otherwise the executor, not the semaphore, becomes the real limit.

        Requests would then queue inside the thread pool where the acquire
        timeout cannot see them, so backpressure silently stops working.
        """
        settings = build(
            upload_dir=tmp_path / "u",
            result_dir=tmp_path / "r",
            inference_max_workers=1,
            inference_max_concurrent=4,
        )
        with pytest.raises(ValueError, match="INFERENCE_MAX_WORKERS"):
            settings.validate_runtime()

    def test_production_rejects_a_placeholder_jwt_secret(self, tmp_path) -> None:
        settings = build(
            app_env="production",
            upload_dir=tmp_path / "u",
            result_dir=tmp_path / "r",
            postgres_password="a-real-password",
            jwt_secret_key="insecure-development-key-change-me",
        )
        with pytest.raises(ValueError, match="placeholder"):
            settings.validate_runtime()

    def test_production_rejects_a_short_jwt_secret(self, tmp_path) -> None:
        settings = build(
            app_env="production",
            upload_dir=tmp_path / "u",
            result_dir=tmp_path / "r",
            postgres_password="a-real-password",
            jwt_secret_key="tooshort",
        )
        with pytest.raises(ValueError, match="32 characters"):
            settings.validate_runtime()

    @pytest.mark.parametrize("password", ["detection", "postgres", "password"])
    def test_production_rejects_well_known_database_passwords(
        self, tmp_path, password: str
    ) -> None:
        settings = build(
            app_env="production",
            upload_dir=tmp_path / "u",
            result_dir=tmp_path / "r",
            postgres_password=password,
            jwt_secret_key="x" * 40,
        )
        with pytest.raises(ValueError, match="well-known default"):
            settings.validate_runtime()

    def test_production_accepts_real_secrets(self, tmp_path) -> None:
        settings = build(
            app_env="production",
            upload_dir=tmp_path / "u",
            result_dir=tmp_path / "r",
            postgres_password="Zx9-correct-horse-battery",
            jwt_secret_key="k" * 40,
        )
        settings.validate_runtime()

    def test_development_tolerates_defaults(self, tmp_path) -> None:
        """Local development must not require secret generation to boot."""
        build(
            app_env="development", upload_dir=tmp_path / "u", result_dir=tmp_path / "r"
        ).validate_runtime()
