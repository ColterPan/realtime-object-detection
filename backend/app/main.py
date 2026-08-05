"""FastAPI application factory and lifespan.

Startup order matters and is deliberate:
  1. Configure logging first, so every later step's output is structured.
  2. Validate settings, so misconfiguration fails immediately with a clear
     message rather than at the first request that touches the bad value.
  3. Load the model. This takes ~50ms and is done once, not per request.
  4. Initialise the database engine.

A model that fails to load does NOT abort startup. The app comes up unhealthy
and reports why via /health. Refusing to start would leave an operator facing a
dead port with the reason buried in container logs.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import detection, health, history, metrics, video
from app.core.config import Settings, get_settings
from app.core.logging_config import configure_logging, get_logger
from app.middleware.error_handler import register_exception_handlers
from app.core.metrics import model_load_duration_seconds
from app.middleware.metrics_middleware import MetricsMiddleware
from app.middleware.rate_limiter import RateLimitMiddleware
from app.middleware.request_context import RequestContextMiddleware
from app.ml.detector import OnnxYoloDetector
from app.ml.registry import ModelRegistry
from app.models import database as db
from app.services.cache_service import CacheService
from app.services.detection_service import DetectionService

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Acquire and release process-wide resources."""
    settings: Settings = get_settings()

    configure_logging(level=settings.log_level, log_format=settings.log_format)
    # Log the *effective* tuning values, not just that we started. Without this,
    # confirming which configuration a running process actually picked up means
    # guessing -- and an env var that silently failed to apply looks identical
    # to one that worked.
    logger.info(
        "starting detection api",
        env=settings.app_env,
        model=settings.default_model,
        max_concurrent=settings.inference_max_concurrent,
        max_workers=settings.inference_max_workers,
        acquire_timeout_s=settings.inference_acquire_timeout_seconds,
        inference_timeout_s=settings.inference_timeout_seconds,
        ort_intra_op_threads=settings.ort_intra_op_threads,
    )

    # Cross-field validation and directory creation. Raises on misconfiguration.
    settings.validate_runtime()

    app.state.detector = None
    app.state.detection_service = None
    # Registry is always constructed; it loads models lazily, so an
    # unavailable variant costs nothing until someone asks for it.
    app.state.model_registry = ModelRegistry(settings)

    try:
        detector = OnnxYoloDetector(
            model_path=settings.default_model_path,
            name=settings.default_model,
            input_size=settings.model_input_size,
            intra_op_threads=settings.ort_intra_op_threads,
            inter_op_threads=settings.ort_inter_op_threads,
        )
        app.state.detector = detector
        app.state.detection_service = DetectionService(detector, settings)
        logger.info(
            "model ready",
            model=detector.name,
            classes=len(detector.class_names),
            load_time_ms=round(detector.load_time_ms, 1),
        )
        model_load_duration_seconds.labels(detector.name).set(
            detector.load_time_ms / 1000.0
        )
    except Exception:
        # Degraded, not dead: /health explains the problem.
        logger.exception(
            "model failed to load; API will report unhealthy",
            model_path=str(settings.default_model_path),
        )

    db.init_engine(settings)

    # Optional by design: a dead cache degrades performance, never
    # availability. connect() logs and continues if Redis is unreachable.
    cache = CacheService(settings)
    await cache.connect()
    app.state.cache = cache

    yield

    logger.info("shutting down")
    if app.state.detection_service is not None:
        app.state.detection_service.shutdown()
    await app.state.cache.close()
    await db.dispose_engine()


def create_app() -> FastAPI:
    """Build the application. A factory, so tests can construct isolated apps."""
    settings = get_settings()

    app = FastAPI(
        title="Real-Time Object Detection API",
        description=(
            "Object detection over images, video, and webcam. "
            "ONNX Runtime on CPU with bounded-concurrency admission control."
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # Order matters: middleware is applied bottom-up, so RequestContext is added
    # last to sit outermost. It must wrap CORS to assign a request ID before
    # anything else can log, including CORS rejections.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Process-Time-Ms", "Retry-After"],
    )
    if settings.metrics_enabled:
        app.add_middleware(MetricsMiddleware)
    if settings.rate_limit_enabled:
        app.add_middleware(
            RateLimitMiddleware,
            limit=settings.rate_limit_requests,
            window_seconds=settings.rate_limit_window_seconds,
        )
    # Added last so it wraps everything else and can assign a request id
    # before any other middleware logs or rejects.
    app.add_middleware(RequestContextMiddleware)

    register_exception_handlers(app)

    app.include_router(health.router, prefix=settings.api_v1_prefix)
    app.include_router(detection.router, prefix=settings.api_v1_prefix)
    app.include_router(video.router, prefix=settings.api_v1_prefix)
    app.include_router(history.router, prefix=settings.api_v1_prefix)
    # Unprefixed: /metrics is the conventional scrape path, and Prometheus
    # scrape configs everywhere assume it.
    if settings.metrics_enabled:
        app.include_router(metrics.router)

    return app


app = create_app()
