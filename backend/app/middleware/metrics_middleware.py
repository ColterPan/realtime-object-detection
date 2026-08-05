"""HTTP metrics collection.

The one thing this must get right is label cardinality. Labelling with the raw
request path would create a distinct time series for every UUID that ever
appears in a URL -- `/detections/{uuid}` alone would grow without bound and
eventually take Prometheus down. So the route TEMPLATE is used instead, read
from the matched Starlette route.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Match

from app.core.metrics import http_request_duration_seconds, http_requests_total

# Requests to unmatched paths all collapse to this single label value, so a
# scanner probing random URLs cannot inflate cardinality.
UNMATCHED = "unmatched"


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = self._route_template(request)
        started = time.perf_counter()

        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:
            # An unhandled exception still becomes a 500 for the client, so it
            # must be counted as one -- otherwise the error rate looks clean
            # precisely when things are worst.
            http_requests_total.labels(request.method, path, "500").inc()
            http_request_duration_seconds.labels(request.method, path).observe(
                time.perf_counter() - started
            )
            raise

        http_requests_total.labels(request.method, path, str(status)).inc()
        http_request_duration_seconds.labels(request.method, path).observe(
            time.perf_counter() - started
        )
        return response

    @staticmethod
    def _route_template(request: Request) -> str:
        """Resolve the route template (`/detections/{detection_id}`).

        Walks the router rather than reading request.scope["route"], because
        this middleware runs BEFORE routing has happened.
        """
        for route in request.app.routes:
            match, _ = route.matches(request.scope)
            if match == Match.FULL:
                return getattr(route, "path", UNMATCHED)
        return UNMATCHED
