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
from contextlib import asynccontextmanager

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


@asynccontextmanager
async def _running_app(
    test_settings: Settings, cache: object | None = None
) -> AsyncGenerator[tuple[AsyncClient, FakeDetector, list[object]], None]:
    """Build the app in-process and yield a client, the detector, and the rows.

    Uses ASGITransport rather than a live server: no port binding, no startup
    wait, and no chance of hitting a stale process left over from another test
    run -- which is a real failure mode on Windows, where killing a background
    server is unreliable.

    `persisted` accumulates every object handed to `session.add` across all
    requests, which is what lets a test assert that a history row was written
    without needing a real database.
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
    if cache is not None:
        app.state.cache = cache

    persisted: list[object] = []

    async def _session_stub() -> AsyncGenerator[object, None]:
        yield _RecordingSession(persisted)

    app.dependency_overrides[get_app_settings] = lambda: test_settings
    app.dependency_overrides[db.get_session] = _session_stub

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client, detector, persisted

    app.state.detection_service.shutdown()
    app.dependency_overrides.clear()


@pytest.fixture
async def api_client(test_settings: Settings) -> AsyncGenerator[AsyncClient, None]:
    """HTTP client wired to the app in-process, with no result cache."""
    async with _running_app(test_settings) as (client, detector, _):
        client.detector = detector  # type: ignore[attr-defined]
        yield client


@pytest.fixture
async def cached_api_client(
    test_settings: Settings,
) -> AsyncGenerator[tuple[AsyncClient, FakeCache, list[object]], None]:
    """Client with a working in-memory result cache, plus the persisted rows.

    A separate fixture because `api_client` sets no `app.state.cache` at all,
    which means the entire cache-hit branch of the detect endpoint went
    unexercised by the fast test suite -- and that is exactly where a real bug
    was hiding. See tests/integration/test_cache_persistence.py.
    """
    cache = FakeCache()
    async with _running_app(test_settings, cache=cache) as (client, _, persisted):
        yield client, cache, persisted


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


class FakeCache:
    """In-memory stand-in for CacheService.

    Mirrors the real key-building rules exactly, because a fake that keys
    differently would pass tests the real cache fails. Everything else is a
    dict.
    """

    def __init__(self) -> None:
        self.store: dict[str, dict[str, object]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def build_key(
        content_hash: str, model: str, confidence: float, iou: float, extra: str = ""
    ) -> str:
        from app.services.cache_service import CacheService

        return CacheService.build_key(content_hash, model, confidence, iou, extra)

    async def get_result(self, key: str) -> dict[str, object] | None:
        payload = self.store.get(key)
        if payload is None:
            self.misses += 1
            return None
        self.hits += 1
        # Copy: the endpoint mutates the returned dict (request_id, cached,
        # created_at), and the real cache hands back a fresh JSON decode each
        # time. A shared reference would let one request corrupt the next.
        return dict(payload)

    async def set_result(self, key: str, payload: dict[str, object]) -> None:
        self.store[key] = dict(payload)


class _RecordingSession:
    """Minimal AsyncSession stand-in.

    Phase 1 API tests exercise routing, validation, and serialisation. Real
    persistence is covered by integration tests against a live Postgres, which
    is the only place ORM behaviour is worth asserting.
    """

    def __init__(self, sink: list[object] | None = None) -> None:
        self.added: list[object] = sink if sink is not None else []

    def add(self, instance: object) -> None:
        self.added.append(instance)

    async def commit(self) -> None: ...
    async def rollback(self) -> None: ...
    async def execute(self, *_args: object, **_kwargs: object) -> object:
        return None
