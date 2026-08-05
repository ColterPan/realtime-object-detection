"""Per-client rate limiting.

Applied only to expensive write paths. Rate-limiting `/health` would break
monitoring, and rate-limiting history reads punishes cheap requests to protect
against expensive ones.

Client identity is the source IP, taken from `X-Forwarded-For` when present.
That header is spoofable by anyone talking directly to the app, so it is trusted
ONLY because nginx sits in front and overwrites it. Exposing this service
without that proxy would make the limiter trivially bypassable -- documented
here rather than assumed.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.core.logging_config import get_logger
from app.models.schemas import ErrorResponse

logger = get_logger(__name__)

# Only paths that cost real CPU or storage.
LIMITED_PREFIXES = ("/api/v1/detect/",)


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(
        self, app: Callable[..., Awaitable[None]], limit: int, window_seconds: int
    ) -> None:
        super().__init__(app)
        self._limit = limit
        self._window = window_seconds

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if not request.url.path.startswith(LIMITED_PREFIXES):
            return await call_next(request)

        cache = getattr(request.app.state, "cache", None)
        if cache is None or not cache.is_connected:
            # No cache means no limiter. Fail open, consistently with
            # CacheService.check_rate_limit.
            return await call_next(request)

        identifier = _client_identifier(request)
        allowed, remaining, reset_in = await cache.check_rate_limit(
            identifier, self._limit, self._window
        )

        if not allowed:
            logger.warning(
                "rate limit exceeded",
                client=identifier,
                path=request.url.path,
                limit=self._limit,
            )
            payload = ErrorResponse(
                error_code="RATE_LIMIT_EXCEEDED",
                message=(
                    f"Rate limit of {self._limit} requests per {self._window}s exceeded."
                ),
                request_id=getattr(request.state, "request_id", None),
            )
            return JSONResponse(
                status_code=429,
                content=payload.model_dump(exclude_none=True),
                headers={
                    "Retry-After": str(reset_in),
                    "X-RateLimit-Limit": str(self._limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_in),
                },
            )

        response = await call_next(request)
        # Standard headers so a well-behaved client can self-throttle rather
        # than discovering the limit by hitting it.
        response.headers["X-RateLimit-Limit"] = str(self._limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(reset_in)
        return response


def _client_identifier(request: Request) -> str:
    """Best-available client identity.

    X-Forwarded-For may contain a chain; the first entry is the original client.
    """
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
