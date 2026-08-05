"""Health and readiness endpoints.

Two distinct questions, deliberately separate:

* **/health** — deep check. Probes the database and reports inference capacity.
  For dashboards and humans. Never cached.
* **/health/live** — liveness. Is the process running? For container
  orchestrators. Must not touch dependencies: a liveness probe that fails when
  the database blips causes the orchestrator to kill a healthy app and turn a
  brief outage into a restart loop.
"""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Request, Response, status
from sqlalchemy import text

from app.api.dependencies import SettingsDep
from app.core.logging_config import get_logger
from app.ml.constants import COCO_CLASSES
from app.models import database as db
from app.models.schemas import (
    HealthResponse,
    HealthStatus,
    InferenceStats,
    ModelInfo,
    ServiceHealth,
)

logger = get_logger(__name__)
router = APIRouter(tags=["health"])

API_VERSION = "0.1.0"


@router.get("/health/live", summary="Liveness probe")
async def liveness() -> dict[str, str]:
    """Process-is-alive check. Touches nothing external, by design."""
    return {"status": "alive"}


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Deep health check",
)
async def health(
    request: Request,
    response: Response,
    session: db.AsyncSessionDep,
    settings: SettingsDep,
) -> HealthResponse:
    """Report component health and live inference capacity.

    Returns 503 when any component is unhealthy so that naive HTTP monitors,
    which only look at status codes, still see the failure.
    """
    services: dict[str, ServiceHealth] = {
        "api": ServiceHealth(status="healthy"),
    }

    services["database"] = await _check_database(session)

    detector = getattr(request.app.state, "detector", None)
    service = getattr(request.app.state, "detection_service", None)

    if detector is None or service is None:
        services["model"] = ServiceHealth(status="unhealthy", detail="model not loaded")
        inference = InferenceStats(
            model_name=settings.default_model,
            in_flight=0,
            capacity=0,
            completed_total=0,
            rejected_total=0,
        )
    else:
        saturated = service.in_flight >= service.capacity
        services["model"] = ServiceHealth(
            # Saturation is "degraded", not "unhealthy": the service is working
            # correctly and shedding load. Reporting it as unhealthy would make
            # an autoscaler or load balancer remove the one node doing its job.
            status="degraded" if saturated else "healthy",
            detail="at capacity" if saturated else None,
        )
        inference = InferenceStats(
            model_name=detector.name,
            in_flight=service.in_flight,
            capacity=service.capacity,
            completed_total=service.completed_total,
            rejected_total=service.rejected_total,
        )

    overall = _aggregate_status(services)
    if overall == "unhealthy":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status=overall,
        timestamp=datetime.now(UTC),
        version=API_VERSION,
        services=services,
        inference=inference,
    )


@router.get("/models", response_model=list[ModelInfo], summary="Available models")
async def list_models(request: Request, settings: SettingsDep) -> list[ModelInfo]:
    """Describe the currently loaded model.

    Phase 4 extends this to a multi-model registry; the response shape is
    already a list so that change is additive rather than breaking.
    """
    registry = getattr(request.app.state, "model_registry", None)
    if registry is None:
        return []

    # Only models whose weights exist on disk. Offering one that would 503 on
    # selection is worse than not offering it.
    return [
        ModelInfo(
            name=spec.name,
            display_name=spec.display_name,
            description=spec.description,
            input_size=settings.model_input_size,
            num_classes=len(COCO_CLASSES),
            loaded=registry.is_loaded(spec.name),
            is_default=spec.name == registry.default_model,
            params_millions=spec.params_millions,
            relative_speed=spec.relative_speed,
            quality=spec.quality,
        )
        for spec in registry.available()
    ]


async def _check_database(session: db.AsyncSessionDep) -> ServiceHealth:
    """`SELECT 1` — proves the pool can hand out a working connection."""
    try:
        await session.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - health checks must never propagate
        logger.error("database health check failed", error=str(exc))
        return ServiceHealth(status="unhealthy", detail="connection failed")
    return ServiceHealth(status="healthy")


def _aggregate_status(services: dict[str, ServiceHealth]) -> HealthStatus:
    """Worst-wins. One unhealthy component makes the whole system unhealthy."""
    statuses = {service.status for service in services.values()}
    if "unhealthy" in statuses:
        return "unhealthy"
    if "degraded" in statuses:
        return "degraded"
    return "healthy"
