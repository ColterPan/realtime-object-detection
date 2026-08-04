"""Request-ID assignment and access logging.

Every request gets an ID, bound into a contextvar so that all downstream log
lines carry it without being passed one. The ID is echoed in the
`X-Request-ID` response header, so a user reporting "request abc123 failed"
gives an operator an exact grep target.

An inbound `X-Request-ID` is honoured when present, which preserves correlation
across a proxy or an upstream service. It is validated before use -- an
unvalidated client-supplied value would end up in log output, where CRLF could
forge log entries.
"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.logging_config import get_logger, request_id_var

logger = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
# Conservative: hex, dashes, alphanumerics. Excludes CR/LF, so a client-supplied
# value cannot inject a forged line into structured log output.
VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9\-]{8,64}$")

# Health and metrics are polled constantly; logging them buries real traffic.
QUIET_PATHS = frozenset({"/api/v1/health", "/metrics", "/favicon.ico"})


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assign a request ID, log the request, and time it."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = self._resolve_request_id(request)
        token = request_id_var.set(request_id)
        request.state.request_id = request_id

        start = time.perf_counter()
        is_quiet = request.url.path in QUIET_PATHS

        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.perf_counter() - start) * 1000
            # The error handler produces the response; this records that the
            # failure happened inside *this* request, with its timing.
            logger.exception(
                "request failed",
                method=request.method,
                path=request.url.path,
                duration_ms=round(duration_ms, 1),
            )
            raise
        finally:
            # Reset even on the exception path, or the ID leaks into whatever
            # coroutine reuses this context.
            request_id_var.reset(token)

        duration_ms = (time.perf_counter() - start) * 1000
        response.headers[REQUEST_ID_HEADER] = request_id
        # Lets clients and load tests measure server time without a clock skew.
        response.headers["X-Process-Time-Ms"] = f"{duration_ms:.1f}"

        if not is_quiet:
            logger.info(
                "request completed",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=round(duration_ms, 1),
                client=request.client.host if request.client else None,
            )
        return response

    @staticmethod
    def _resolve_request_id(request: Request) -> str:
        """Reuse a valid inbound ID, otherwise mint one."""
        inbound = request.headers.get(REQUEST_ID_HEADER)
        if inbound and VALID_REQUEST_ID.match(inbound):
            return inbound
        return uuid.uuid4().hex
