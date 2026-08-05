"""Redis-backed result cache and rate limiter.

Governing rule: **a dead cache must degrade performance, never availability.**
Every operation here swallows connection errors and returns a miss. A caching
layer that can take the service down is worse than no caching layer, because it
adds a failure mode without adding a guarantee.

The cache key is the SHA-256 of the image bytes plus the parameters that affect
the result. Content-addressing means re-uploading the same file is free, and it
sidesteps cache invalidation entirely: different bytes are simply a different
key, so a stale entry cannot exist.
"""

from __future__ import annotations

import json
import time
from typing import Any

import redis.asyncio as redis
from redis.exceptions import RedisError

from app.core.config import Settings
from app.core.logging_config import get_logger

logger = get_logger(__name__)

RESULT_PREFIX = "detection:result:"
RATE_PREFIX = "ratelimit:"


class CacheService:
    """Optional cache. Every method is safe to call when Redis is down."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: redis.Redis | None = None
        self.hits = 0
        self.misses = 0
        self.errors = 0

    async def connect(self) -> None:
        """Open the connection pool. Failure is logged, not raised."""
        try:
            self._client = redis.Redis(
                host=self._settings.redis_host,
                port=self._settings.redis_port,
                db=self._settings.redis_db,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
                health_check_interval=30,
            )
            await self._client.ping()
            logger.info("cache connected", host=self._settings.redis_host)
        except (RedisError, OSError) as exc:
            # Deliberately not fatal: the app must still serve requests.
            logger.warning("cache unavailable; continuing without it", error=str(exc))
            self._client = None

    async def close(self) -> None:
        if self._client is not None:
            # aclose() exists at runtime on redis-py's asyncio client; the
            # bundled stubs still only declare the deprecated close().
            await self._client.aclose()  # type: ignore[attr-defined]
            self._client = None

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    @property
    def hit_ratio(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0

    @staticmethod
    def build_key(
        content_hash: str,
        model: str,
        confidence: float,
        iou: float,
        extra: str = "",
    ) -> str:
        """Content-addressed key.

        Thresholds are part of the key because they change the output: the same
        image at 0.25 and at 0.80 are genuinely different results, and conflating
        them would serve the wrong one.
        """
        return f"{RESULT_PREFIX}{model}:{confidence:.3f}:{iou:.3f}:{extra}:{content_hash}"

    async def get_result(self, key: str) -> dict[str, Any] | None:
        """Fetch a cached result, or None on miss, error, or no cache."""
        if self._client is None:
            return None
        try:
            raw = await self._client.get(key)
        except (RedisError, OSError) as exc:
            self.errors += 1
            logger.warning("cache read failed", error=str(exc))
            return None

        if raw is None:
            self.misses += 1
            return None

        try:
            payload: dict[str, Any] = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            # A corrupt entry is a miss, not an error the caller should see.
            self.misses += 1
            logger.warning("discarding malformed cache entry", key=key)
            return None

        self.hits += 1
        return payload

    async def set_result(
        self, key: str, payload: dict[str, Any], ttl_seconds: int | None = None
    ) -> None:
        """Store a result. Silently does nothing when the cache is unavailable."""
        if self._client is None:
            return
        ttl = ttl_seconds if ttl_seconds is not None else self._settings.cache_ttl_seconds
        if ttl <= 0:
            return
        try:
            await self._client.setex(key, ttl, json.dumps(payload, default=str))
        except (RedisError, OSError, TypeError) as exc:
            self.errors += 1
            logger.warning("cache write failed", error=str(exc))

    async def check_rate_limit(
        self, identifier: str, limit: int, window_seconds: int
    ) -> tuple[bool, int, int]:
        """Fixed-window rate limit. Returns (allowed, remaining, reset_seconds).

        Fixed window rather than sliding: it is one INCR plus one EXPIRE, done
        atomically in a pipeline, versus a sorted-set read-modify-write per
        request. The known cost is burstiness at a window boundary -- up to 2x
        the limit across two adjacent windows. For protecting a CPU-bound
        inference endpoint that is an acceptable trade, and the semaphore in
        DetectionService is the real backstop anyway.

        **Fails open.** If Redis is unreachable the request is allowed. A rate
        limiter that takes the API down when its own dependency fails has
        inverted its purpose.
        """
        if self._client is None:
            return True, limit, window_seconds

        window = int(time.time()) // window_seconds
        key = f"{RATE_PREFIX}{identifier}:{window}"

        try:
            async with self._client.pipeline(transaction=True) as pipe:
                pipe.incr(key)
                pipe.expire(key, window_seconds)
                count, _ = await pipe.execute()
        except (RedisError, OSError) as exc:
            self.errors += 1
            logger.warning("rate limit check failed; allowing", error=str(exc))
            return True, limit, window_seconds

        used = int(count)
        reset_in = window_seconds - (int(time.time()) % window_seconds)
        return used <= limit, max(0, limit - used), reset_in
