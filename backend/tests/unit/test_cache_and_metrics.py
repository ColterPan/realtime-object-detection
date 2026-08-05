"""Tests for the cache, the rate limiter, and metrics cardinality.

Three pieces of logic that were verified by hand against a running stack but
had no automated coverage. Each has a specific way of being quietly wrong:

  * The cache can fail CLOSED, taking the API down when Redis blips.
  * The rate limiter can fail CLOSED, doing the same.
  * The metrics middleware can label by raw path, growing time series without
    bound until Prometheus falls over.

None of those show up as a test failure elsewhere.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.core.metrics import http_requests_total
from app.middleware.metrics_middleware import UNMATCHED, MetricsMiddleware
from app.services.cache_service import CacheService


class TestCacheKey:
    def test_key_includes_every_input_that_changes_the_result(self) -> None:
        base = CacheService.build_key("abc123", "yolov8n", 0.25, 0.45)
        assert "abc123" in base
        assert "yolov8n" in base

        # Each of these produces a genuinely different detection set, so each
        # must produce a different key.
        assert base != CacheService.build_key("abc123", "yolov8s", 0.25, 0.45)
        assert base != CacheService.build_key("abc123", "yolov8n", 0.50, 0.45)
        assert base != CacheService.build_key("abc123", "yolov8n", 0.25, 0.70)
        assert base != CacheService.build_key("abc123", "yolov8n", 0.25, 0.45, "50:1:")
        assert base != CacheService.build_key("def456", "yolov8n", 0.25, 0.45)

    def test_identical_inputs_produce_identical_keys(self) -> None:
        """The whole point: the same upload must hit, not miss."""
        assert CacheService.build_key("h", "m", 0.25, 0.45, "x") == (
            CacheService.build_key("h", "m", 0.25, 0.45, "x")
        )

    def test_thresholds_are_rounded_consistently(self) -> None:
        """Float formatting must not make 0.25 and 0.2500001 different keys."""
        assert CacheService.build_key("h", "m", 0.25, 0.45) == (
            CacheService.build_key("h", "m", 0.2500001, 0.4500001)
        )


class TestCacheFailsOpen:
    """A dead cache must degrade performance, never availability."""

    async def test_get_returns_none_when_not_connected(
        self, test_settings: Settings
    ) -> None:
        cache = CacheService(test_settings)
        assert cache.is_connected is False
        assert await cache.get_result("any-key") is None

    async def test_set_is_a_silent_noop_when_not_connected(
        self, test_settings: Settings
    ) -> None:
        cache = CacheService(test_settings)
        await cache.set_result("k", {"a": 1})  # must not raise

    async def test_connect_to_a_dead_host_does_not_raise(self) -> None:
        """Startup must survive Redis being down."""
        settings = Settings(redis_host="127.0.0.1", redis_port=1)
        cache = CacheService(settings)
        await cache.connect()
        assert cache.is_connected is False
        await cache.close()

    async def test_rate_limit_allows_when_not_connected(
        self, test_settings: Settings
    ) -> None:
        """A limiter that blocks traffic when its own dependency fails has
        inverted its purpose."""
        cache = CacheService(test_settings)
        allowed, remaining, reset = await cache.check_rate_limit("ip", 100, 60)
        assert allowed is True
        assert remaining == 100
        assert reset == 60

    def test_hit_ratio_is_zero_before_any_traffic(self, test_settings: Settings) -> None:
        """Must not divide by zero on a fresh process."""
        assert CacheService(test_settings).hit_ratio == 0.0

    def test_hit_ratio_tracks_outcomes(self, test_settings: Settings) -> None:
        cache = CacheService(test_settings)
        cache.hits = 3
        cache.misses = 1
        assert cache.hit_ratio == 0.75


class TestMetricsCardinality:
    """Label with the route TEMPLATE, never the expanded path.

    `/detections/{uuid}` labelled raw would create one time series per detection
    id. That grows without bound and eventually takes Prometheus down -- the
    classic way a metrics change causes an outage in the thing meant to observe
    outages.
    """

    @pytest.fixture
    def app(self) -> FastAPI:
        application = FastAPI()
        application.add_middleware(MetricsMiddleware)

        @application.get("/api/v1/items/{item_id}")
        async def get_item(item_id: str) -> dict[str, str]:
            return {"id": item_id}

        @application.get("/api/v1/health")
        async def health() -> dict[str, str]:
            return {"status": "ok"}

        return application

    async def test_path_parameters_collapse_to_one_label(self, app: FastAPI) -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            for item_id in ("aaa", "bbb", "ccc", "ddd"):
                assert (await client.get(f"/api/v1/items/{item_id}")).status_code == 200

        labelled = [
            sample
            for metric in http_requests_total.collect()
            for sample in metric.samples
            if sample.labels.get("path") == "/api/v1/items/{item_id}"
        ]
        assert labelled, "expected the templated path label"

        # The concrete ids must NOT appear as labels.
        all_paths = {
            sample.labels.get("path")
            for metric in http_requests_total.collect()
            for sample in metric.samples
        }
        assert not any(p and p.endswith("/aaa") for p in all_paths)

    async def test_unmatched_paths_collapse_to_a_single_label(self, app: FastAPI) -> None:
        """A scanner probing random URLs must not inflate cardinality."""
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            for path in ("/nope", "/also-nope", "/wp-admin.php"):
                await client.get(path)

        all_paths = {
            sample.labels.get("path")
            for metric in http_requests_total.collect()
            for sample in metric.samples
        }
        assert UNMATCHED in all_paths
        assert "/wp-admin.php" not in all_paths

    async def test_status_code_is_recorded(self, app: FastAPI) -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            await client.get("/api/v1/health")

        statuses = {
            sample.labels.get("status")
            for metric in http_requests_total.collect()
            for sample in metric.samples
            if sample.labels.get("path") == "/api/v1/health"
        }
        assert "200" in statuses
