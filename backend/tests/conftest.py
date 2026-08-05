"""Shared pytest fixtures.

The fake detector is the important piece: it makes admission-control behaviour
testable without loading a real model. Real inference takes ~80ms and cannot be
paused, so testing "does the semaphore actually block the third caller" against
it would be a race. A detector with a controllable delay makes that
deterministic.
"""

from __future__ import annotations

import threading
import time
from collections.abc import AsyncGenerator, Iterator

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings, get_settings
from app.ml.types import BoundingBox, Detection, InferenceResult


class FakeDetector:
    """Detector stand-in with a controllable delay and call tracking.

    Satisfies the `Detector` Protocol structurally -- no inheritance, which is
    the point of using a Protocol rather than an ABC.
    """

    def __init__(
        self,
        delay_seconds: float = 0.0,
        detections: tuple[Detection, ...] | None = None,
        name: str = "fake-model",
    ) -> None:
        self._delay = delay_seconds
        self._name = name
        self._detections = detections if detections is not None else _sample_detections()

        self.call_count = 0
        self.max_observed_concurrency = 0
        self._active = 0
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._name

    @property
    def class_names(self) -> tuple[str, ...]:
        return ("person", "bicycle", "car", "motorcycle", "airplane", "bus")

    @property
    def input_size(self) -> int:
        return 640

    @property
    def load_time_ms(self) -> float:
        return 1.0

    def detect(
        self,
        image_bgr: np.ndarray,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
        class_agnostic: bool = False,
        allowed_classes: frozenset[str] | None = None,
    ) -> InferenceResult:
        with self._lock:
            self.call_count += 1
            self._active += 1
            # Peak simultaneous callers -- this is what proves the semaphore
            # limit is actually enforced rather than merely configured.
            self.max_observed_concurrency = max(
                self.max_observed_concurrency, self._active
            )

        try:
            if self._delay:
                time.sleep(self._delay)
            kept = tuple(
                d for d in self._detections if d.confidence >= confidence_threshold
            )
            if allowed_classes is not None:
                kept = tuple(d for d in kept if d.class_name in allowed_classes)
            kept = kept[:max_detections]
            return InferenceResult(
                detections=kept,
                preprocess_ms=1.0,
                inference_ms=self._delay * 1000 or 1.0,
                postprocess_ms=1.0,
            )
        finally:
            with self._lock:
                self._active -= 1


def _sample_detections() -> tuple[Detection, ...]:
    return (
        Detection(0, "person", 0.92, BoundingBox(10.0, 20.0, 110.0, 220.0)),
        Detection(2, "car", 0.81, BoundingBox(200.0, 150.0, 400.0, 300.0)),
        Detection(0, "person", 0.35, BoundingBox(420.0, 100.0, 480.0, 260.0)),
    )


@pytest.fixture
def sample_detections() -> tuple[Detection, ...]:
    return _sample_detections()


@pytest.fixture
def test_settings() -> Iterator[Settings]:
    """Settings tuned for fast, deterministic tests."""
    get_settings.cache_clear()
    settings = Settings(
        app_env="test",
        log_level="WARNING",
        inference_max_concurrent=2,
        inference_max_workers=2,
        inference_acquire_timeout_seconds=0.3,
        inference_timeout_seconds=5.0,
        rate_limit_enabled=False,
    )
    yield settings
    get_settings.cache_clear()


@pytest.fixture
def blank_image() -> np.ndarray:
    return np.full((480, 640, 3), 128, dtype=np.uint8)


@pytest.fixture
async def api_client(test_settings: Settings) -> AsyncGenerator[AsyncClient, None]:
    """HTTP client wired to the app in-process.

    Uses ASGITransport rather than a live server: no port binding, no startup
    wait, and no chance of hitting a stale process left over from another test
    run -- which is a real failure mode on Windows, where killing a background
    server is unreliable.
    """
    from fastapi import FastAPI

    from app.api.dependencies import get_app_settings
    from app.api.routes import detection, health
    from app.middleware.error_handler import register_exception_handlers
    from app.middleware.request_context import RequestContextMiddleware
    from app.models import database as db
    from app.services.detection_service import DetectionService

    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(health.router, prefix="/api/v1")
    app.include_router(detection.router, prefix="/api/v1")

    detector = FakeDetector()
    app.state.detector = detector
    app.state.detection_service = DetectionService(detector, test_settings)
    app.state.model_registry = StubRegistry(detector)

    async def _session_stub() -> AsyncGenerator[object, None]:
        yield _RecordingSession()

    app.dependency_overrides[get_app_settings] = lambda: test_settings
    app.dependency_overrides[db.get_session] = _session_stub

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        client.detector = detector  # type: ignore[attr-defined]
        yield client

    app.state.detection_service.shutdown()
    app.dependency_overrides.clear()


class StubRegistry:
    """Minimal ModelRegistry stand-in for API tests.

    Returns the same FakeDetector regardless of the requested model, but still
    enforces the real name allowlist -- so a test asserting that an unknown
    model is rejected exercises the same validation path as production.
    """

    def __init__(self, detector: object, default: str = "fake-model") -> None:
        self._detector = detector
        self._default = default

    @property
    def default_model(self) -> str:
        return self._default

    def available(self) -> list[object]:
        from app.ml.registry import AVAILABLE_MODELS

        return list(AVAILABLE_MODELS)

    def loaded_names(self) -> list[str]:
        return [self._default]

    def is_loaded(self, name: str) -> bool:
        return name == self._default

    def resolve(self, requested: str | None) -> str:
        from app.ml.registry import MODEL_SPECS
        from app.utils.exceptions import ValidationError

        if requested is None or requested == self._default:
            return self._default
        if requested not in MODEL_SPECS:
            raise ValidationError(f"unknown model {requested!r}")
        return requested

    def get(self, name: str | None = None) -> object:
        self.resolve(name)
        return self._detector


class _RecordingSession:
    """Minimal AsyncSession stand-in.

    Phase 1 API tests exercise routing, validation, and serialisation. Real
    persistence is covered by integration tests against a live Postgres, which
    is the only place ORM behaviour is worth asserting.
    """

    def __init__(self) -> None:
        self.added: list[object] = []

    def add(self, instance: object) -> None:
        self.added.append(instance)

    async def commit(self) -> None: ...
    async def rollback(self) -> None: ...
    async def execute(self, *_args: object, **_kwargs: object) -> object:
        return None
