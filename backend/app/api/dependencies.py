"""FastAPI dependency providers.

Singletons (the detector, the detection service) are built once during lifespan
startup and stored on `app.state`. Resolving them through dependencies rather
than importing module globals is what lets tests inject fakes without patching.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings, get_settings
from app.ml.detector import OnnxYoloDetector
from app.ml.registry import ModelRegistry
from app.services.detection_service import DetectionService
from app.utils.exceptions import ModelLoadError


def get_app_settings() -> Settings:
    return get_settings()


def get_detection_service(request: Request) -> DetectionService:
    """The process-wide detection service.

    Raises ModelLoadError -> 503 if the model failed to load at startup. The app
    still serves /health in that state, so an operator can see *why* it is
    unhealthy instead of meeting a dead port.
    """
    service: DetectionService | None = getattr(
        request.app.state, "detection_service", None
    )
    if service is None:
        raise ModelLoadError(
            "Detection service is unavailable; the model failed to load at startup."
        )
    return service


def get_detector(request: Request) -> OnnxYoloDetector:
    detector: OnnxYoloDetector | None = getattr(request.app.state, "detector", None)
    if detector is None:
        raise ModelLoadError("Model is not loaded.")
    return detector


def get_model_registry(request: Request) -> ModelRegistry:
    """The process-wide model registry."""
    registry: ModelRegistry | None = getattr(request.app.state, "model_registry", None)
    if registry is None:
        raise ModelLoadError("Model registry is unavailable.")
    return registry


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
RegistryDep = Annotated[ModelRegistry, Depends(get_model_registry)]
DetectionServiceDep = Annotated[DetectionService, Depends(get_detection_service)]
DetectorDep = Annotated[OnnxYoloDetector, Depends(get_detector)]
