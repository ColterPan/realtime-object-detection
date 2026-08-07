"""Image detection endpoint."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, File, Form, Query, Request, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import DetectionServiceDep, RegistryDep, SettingsDep
from app.core.logging_config import get_logger
from app.models import database as db
from app.models.schemas import (
    DetectionSchema,
    DetectionSummary,
    ErrorResponse,
    ImageDetectionResponse,
    TimingSchema,
)
from app.utils.exceptions import ValidationError
from app.utils.validators import (
    ALLOWED_IMAGE_EXTENSIONS,
    enforce_size_limit,
    validate_extension,
    validate_image_header,
)

logger = get_logger(__name__)
router = APIRouter(tags=["detection"])


async def read_upload_within_limit(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload, aborting as soon as the cap is exceeded.

    Chunked rather than `await upload.read()`: reading first and checking after
    means a 2 GB upload is already resident before anyone objects. This stops at
    the limit plus at most one chunk.
    """
    chunk_size = 1024 * 1024
    chunks: list[bytes] = []
    total = 0

    while chunk := await upload.read(chunk_size):
        total += len(chunk)
        # Raises PayloadTooLargeError -> 413.
        enforce_size_limit(total, max_bytes)
        chunks.append(chunk)

    if total == 0:
        raise ValidationError("uploaded file is empty")
    return b"".join(chunks)


@router.post(
    "/detect/image",
    response_model=ImageDetectionResponse,
    status_code=status.HTTP_200_OK,
    summary="Detect objects in an image",
    responses={
        400: {"model": ErrorResponse, "description": "Malformed or undecodable image"},
        413: {"model": ErrorResponse, "description": "File or pixel count too large"},
        415: {"model": ErrorResponse, "description": "Unsupported media type"},
        422: {"model": ErrorResponse, "description": "Invalid parameters"},
        503: {
            "model": ErrorResponse,
            "description": "At capacity — retry after `Retry-After` seconds",
        },
        504: {"model": ErrorResponse, "description": "Inference timed out"},
    },
)
async def detect_image(
    request: Request,
    service: DetectionServiceDep,
    registry: RegistryDep,
    settings: SettingsDep,
    session: db.AsyncSessionDep,
    image: UploadFile = File(description="Image file (jpg, png, bmp, webp)"),
    confidence_threshold: float | None = Form(default=None, ge=0.0, le=1.0),
    iou_threshold: float | None = Form(default=None, ge=0.0, le=1.0),
    model: str | None = Form(
        default=None, description="yolov8n | yolov8s | yolov8m. Larger is slower."
    ),
    max_detections: int = Form(
        default=100, ge=1, le=300, description="Cap on returned boxes."
    ),
    class_agnostic: bool = Form(
        default=False,
        description=(
            "Suppress overlapping boxes across classes. Useful when one "
            "out-of-vocabulary object collects several conflicting labels."
        ),
    ),
    classes: str | None = Form(
        default=None, description="Comma-separated class allowlist, e.g. 'person,car'."
    ),
    persist: bool = Query(default=True, description="Store the result in history"),
) -> ImageDetectionResponse:
    """Run object detection on an uploaded image.

    Validation order is deliberately cheapest-first: extension, then size, then
    magic bytes, then declared dimensions, then decode. Each gate rejects input
    the next one would otherwise have to trust.

    Returns 503 with `Retry-After` when inference is saturated. That is
    backpressure working as designed, not a fault — see
    docs/adr/0002-bounded-concurrency.md.
    """
    request_id = uuid.uuid4()

    suffix = validate_extension(image.filename or "", ALLOWED_IMAGE_EXTENSIONS)
    raw = await read_upload_within_limit(image, settings.max_upload_bytes)

    # Content hash identifies duplicate uploads; becomes the cache key in Phase 2.
    content_hash = hashlib.sha256(raw).hexdigest()

    # Header-only: magic bytes and declared dimensions, no pixels decoded. Cheap
    # enough to run before admission control, so malformed uploads are rejected
    # without consuming an inference slot.
    width, height = validate_image_header(raw, settings.max_image_pixels)

    logger.info(
        "image accepted",
        filename_suffix=suffix,
        bytes=len(raw),
        width=width,
        height=height,
        content_hash=content_hash[:12],
    )

    resolved_model = registry.resolve(model)
    allowed_classes = _parse_class_filter(classes)

    effective_confidence = (
        confidence_threshold
        if confidence_threshold is not None
        else settings.default_confidence_threshold
    )
    effective_iou = (
        iou_threshold if iou_threshold is not None else settings.default_iou_threshold
    )

    # Content-addressed cache. Identical bytes at identical thresholds produce
    # an identical result, so a repeat upload costs nothing and never consumes
    # an inference slot. Thresholds are part of the key because they change the
    # output; the model name is, because switching models must not serve the
    # previous model's answers.
    cache = getattr(request.app.state, "cache", None)
    cache_key: str | None = None
    if cache is not None:
        # `persist` is deliberately NOT part of the key. It changes what we do
        # with the result, not what the result is, and keying on it would store
        # the same answer twice.
        cache_key = cache.build_key(
            content_hash,
            resolved_model,
            effective_confidence,
            effective_iou,
            extra=f"{max_detections}:{int(class_agnostic)}:{classes or ''}",
        )
        cached = await cache.get_result(cache_key)
        if cached is not None:
            logger.info("cache hit", content_hash=content_hash[:12])
            # Fresh request_id: this is a distinct request that happened to be
            # answerable from cache, and the id must still correlate with logs.
            cached["request_id"] = str(request_id)
            cached["cached"] = True
            # Refresh the timestamp too. It dates THIS response, and leaving the
            # original would disagree with the history row written below, which
            # the database stamps with now().
            cached["created_at"] = datetime.now(UTC)
            cached_response = ImageDetectionResponse.model_validate(cached)

            # A cache hit still persists. It used to return here, on the theory
            # that "the original request already stored the row" -- which is
            # false whenever that original ran with persist=false. The caller
            # then got a 200 and a request_id that resolved to nothing.
            #
            # Caching exists to skip INFERENCE, which costs ~56-560 ms. Skipping
            # a single INSERT saves nothing worth an inconsistent contract.
            if persist:
                await _persist(
                    session=session,
                    response=cached_response,
                    content_hash=content_hash,
                    settings_confidence=effective_confidence,
                    settings_iou=effective_iou,
                )
            return cached_response

    # Decode happens inside the admission slot and on the thread pool. Decoding
    # before this point would mean paying full decode cost for requests about to
    # be rejected, and would block the event loop while doing it.
    outcome = await service.detect_encoded(
        raw,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        detector=registry.get(resolved_model),
        max_detections=max_detections,
        class_agnostic=class_agnostic,
        allowed_classes=allowed_classes,
    )

    detections = [DetectionSchema.from_ml(d) for d in outcome.detections]

    response = ImageDetectionResponse(
        request_id=request_id,
        model_name=outcome.model_name,
        image_width=width,
        image_height=height,
        detections=detections,
        summary=DetectionSummary.from_detections(outcome.detections),
        timing=TimingSchema(
            preprocess_ms=round(outcome.preprocess_ms, 2),
            inference_ms=round(outcome.inference_ms, 2),
            postprocess_ms=round(outcome.postprocess_ms, 2),
            queue_wait_ms=round(outcome.queue_wait_ms, 2),
            total_ms=round(outcome.total_ms, 2),
        ),
        created_at=datetime.now(UTC),
    )

    # Both the cold path and the cache-hit path above persist through this one
    # call, built from the response object rather than from whatever locals
    # happen to be in scope. That is what stops them drifting apart again.
    if persist:
        await _persist(
            session=session,
            response=response,
            content_hash=content_hash,
            settings_confidence=effective_confidence,
            settings_iou=effective_iou,
        )

    if cache is not None and cache_key is not None:
        # Written after persistence, so a cached response can never be newer
        # than the history row it corresponds to.
        await cache.set_result(cache_key, response.model_dump(mode="json"))

    return response


async def _persist(
    *,
    session: AsyncSession,
    response: ImageDetectionResponse,
    content_hash: str,
    settings_confidence: float,
    settings_iou: float,
) -> None:
    """Write the detection and its normalised objects.

    Takes the finished response rather than the raw inference outcome, so that a
    cache hit -- which has a response but no outcome -- persists through exactly
    the same code. Anything added to the response is therefore stored by both
    paths automatically.

    Called inside the request's transaction; `get_session` commits on success
    and rolls back on any exception, so a partial write cannot be committed.
    """
    record = db.Detection(
        id=uuid.uuid4(),
        request_id=response.request_id,
        source_type="image",
        content_hash=content_hash,
        model_name=response.model_name,
        confidence_threshold=settings_confidence,
        iou_threshold=settings_iou,
        processing_time_ms=int(response.timing.total_ms),
        queue_wait_ms=int(response.timing.queue_wait_ms),
        objects_detected=len(response.detections),
        image_width=response.image_width,
        image_height=response.image_height,
        # JSONB copy: replays the exact response without a join or a migration.
        detection_data={
            "detections": [d.model_dump() for d in response.detections],
            "summary": response.summary.model_dump(),
        },
        status="success",
    )
    record.objects = [
        db.DetectedObject(
            class_id=d.class_id,
            class_name=d.class_name,
            confidence=d.confidence,
            bbox_x1=d.bbox.x1,
            bbox_y1=d.bbox.y1,
            bbox_x2=d.bbox.x2,
            bbox_y2=d.bbox.y2,
        )
        for d in response.detections
    ]
    session.add(record)


def _parse_class_filter(raw: str | None) -> frozenset[str] | None:
    """Parse a comma-separated class allowlist.

    Unknown names are rejected rather than silently ignored: a typo like
    "peson" would otherwise filter everything out and look like the model
    failing to detect anything.
    """
    if not raw or not raw.strip():
        return None

    from app.ml.constants import COCO_CLASSES

    requested = {name.strip().lower() for name in raw.split(",") if name.strip()}
    unknown = requested - set(COCO_CLASSES)
    if unknown:
        raise ValidationError(
            f"unknown class name(s): {sorted(unknown)}. "
            "The model recognises only the 80 COCO classes.",
            unknown=sorted(unknown),
        )
    return frozenset(requested)
