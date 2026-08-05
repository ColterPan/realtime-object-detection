"""Prometheus scrape endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response

from app.core.metrics import (
    REGISTRY,
    cache_operations_total,
    inference_capacity,
    inference_in_flight,
)

router = APIRouter(tags=["observability"], include_in_schema=False)

# prometheus_client's own constant, spelled out to avoid an import solely for it.
CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    """Expose metrics in Prometheus text format.

    Gauges are refreshed at scrape time rather than being written on every
    request. A gauge describes a current value, so sampling it when someone
    asks is both cheaper and less prone to drifting out of sync than
    incrementing and decrementing it from multiple code paths.

    Excluded from the OpenAPI schema: it is an operational endpoint, not part
    of the API contract.
    """
    from prometheus_client import generate_latest

    service = getattr(request.app.state, "detection_service", None)
    if service is not None:
        inference_in_flight.set(service.in_flight)
        inference_capacity.set(service.capacity)

    cache = getattr(request.app.state, "cache", None)
    if cache is not None:
        # Counters must only ever increase, so absolute totals are assigned via
        # the private _value rather than inc()'d, which would double-count on
        # every scrape.
        cache_operations_total.labels("hit")._value.set(cache.hits)
        cache_operations_total.labels("miss")._value.set(cache.misses)
        cache_operations_total.labels("error")._value.set(cache.errors)

    return Response(content=generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
