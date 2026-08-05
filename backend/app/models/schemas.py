"""Pydantic schemas for request validation and response serialisation.

These are the API contract. They are deliberately separate from the SQLAlchemy
models: coupling the wire format to the table layout means every schema change
becomes a migration, and every column becomes public API.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.ml.types import Detection as MLDetection

# Shared constrained types, so the same bounds apply everywhere they appear.
ConfidenceThreshold = Annotated[float, Field(ge=0.0, le=1.0)]
IouThreshold = Annotated[float, Field(ge=0.0, le=1.0)]


class BoundingBoxSchema(BaseModel):
    """Box in original-image pixel coordinates."""

    model_config = ConfigDict(frozen=True)

    x1: float = Field(description="Left edge, pixels from image left")
    y1: float = Field(description="Top edge, pixels from image top")
    x2: float = Field(description="Right edge")
    y2: float = Field(description="Bottom edge")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


class DetectionSchema(BaseModel):
    """A single detected object."""

    model_config = ConfigDict(frozen=True)

    class_id: int = Field(description="COCO class index (0-79)")
    class_name: str = Field(description="Human-readable class label")
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBoxSchema

    @classmethod
    def from_ml(cls, detection: MLDetection) -> DetectionSchema:
        return cls(
            class_id=detection.class_id,
            class_name=detection.class_name,
            confidence=round(detection.confidence, 4),
            bbox=BoundingBoxSchema(
                x1=round(detection.bbox.x1, 2),
                y1=round(detection.bbox.y1, 2),
                x2=round(detection.bbox.x2, 2),
                y2=round(detection.bbox.y2, 2),
            ),
        )


class DetectionSummary(BaseModel):
    """Aggregate view, so clients need not recompute it from the array."""

    total_objects: int
    unique_classes: int
    top_class: str | None = None
    class_counts: dict[str, int] = Field(default_factory=dict)

    @classmethod
    def from_detections(cls, detections: tuple[MLDetection, ...]) -> DetectionSummary:
        counts: dict[str, int] = {}
        for detection in detections:
            counts[detection.class_name] = counts.get(detection.class_name, 0) + 1

        top_class = max(counts, key=lambda name: counts[name]) if counts else None
        return cls(
            total_objects=len(detections),
            unique_classes=len(counts),
            top_class=top_class,
            class_counts=dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        )


class TimingSchema(BaseModel):
    """Latency breakdown.

    Split by stage because the stages have different remedies: high inference
    time means choose a smaller model, high queue wait means add capacity.
    """

    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    queue_wait_ms: float
    total_ms: float


class ImageDetectionResponse(BaseModel):
    """Response for POST /detect/image."""

    request_id: uuid.UUID
    status: Literal["success"] = "success"
    model_name: str
    image_width: int
    image_height: int
    detections: list[DetectionSchema]
    summary: DetectionSummary
    timing: TimingSchema
    cached: bool = Field(
        default=False, description="True if served from the result cache"
    )
    created_at: datetime


class ErrorResponse(BaseModel):
    """Uniform error envelope for every non-2xx response.

    `error_code` is stable and machine-readable; `message` is human-facing and
    may be reworded. Clients branch on the code, never on the message.
    """

    error_code: str = Field(description="Stable, machine-readable error identifier")
    message: str = Field(description="Human-readable explanation")
    request_id: str | None = Field(
        default=None, description="Correlates with server logs"
    )
    details: dict[str, object] | None = None


# Named alias so the health aggregation logic and both models share one
# definition; widening any of them to `str` would let an invalid status through.
HealthStatus = Literal["healthy", "degraded", "unhealthy"]


class ServiceHealth(BaseModel):
    status: HealthStatus
    detail: str | None = None


class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: HealthStatus
    timestamp: datetime
    version: str
    services: dict[str, ServiceHealth]
    inference: InferenceStats


class InferenceStats(BaseModel):
    """Live capacity view. Drives the Prometheus gauges in Phase 3."""

    model_name: str
    in_flight: int
    capacity: int
    completed_total: int
    rejected_total: int


class ModelInfo(BaseModel):
    """A selectable model. Speed figures are measured, not estimated."""

    name: str
    display_name: str = ""
    description: str = ""
    input_size: int
    num_classes: int
    loaded: bool
    is_default: bool = False
    params_millions: float = 0.0
    relative_speed: str = ""
    quality: str = ""
    load_time_ms: float | None = None


# Resolve the forward reference from HealthResponse to InferenceStats.
HealthResponse.model_rebuild()


# ---------------------------------------------------------------------------
# Video (Phase 2)
# ---------------------------------------------------------------------------


class VideoSubmissionResponse(BaseModel):
    """202 response for POST /detect/video."""

    task_id: uuid.UUID
    status: Literal["queued"] = "queued"
    size_bytes: int
    skip_frames: int
    progress_url: str
    result_url: str


class VideoProgressResponse(BaseModel):
    """Poll response for a running video task."""

    task_id: str
    # Celery's own state names, passed through rather than remapped: an
    # operator reading these should be able to correlate them with Celery's
    # docs and tooling directly.
    state: str
    percent: float = Field(ge=0.0, le=100.0)
    frames_processed: int
    frames_total: int
    elapsed_seconds: float
    estimated_remaining_seconds: float | None = None
    ready: bool
    failed: bool


# ---------------------------------------------------------------------------
# History and statistics (Phase 2)
# ---------------------------------------------------------------------------


class DetectionHistoryItem(BaseModel):
    """One row in the history list. Deliberately lighter than the full result:
    a history page of 50 items should not ship 50 full detection arrays."""

    id: uuid.UUID
    request_id: uuid.UUID
    source_type: str
    model_name: str
    objects_detected: int
    processing_time_ms: int
    image_width: int | None = None
    image_height: int | None = None
    status: str
    created_at: datetime


class PaginatedHistory(BaseModel):
    total_count: int
    page: int
    page_size: int
    total_pages: int
    items: list[DetectionHistoryItem]


class ClassCount(BaseModel):
    class_name: str
    count: int
    percentage: float


class TimeSeriesPoint(BaseModel):
    timestamp: datetime
    count: int
    avg_latency_ms: float


class StatisticsResponse(BaseModel):
    """Aggregate statistics over a time window."""

    total_detections: int
    total_objects: int
    unique_classes: int
    avg_latency_ms: float
    p95_latency_ms: float
    success_rate: float
    top_classes: list[ClassCount]
    time_series: list[TimeSeriesPoint]
    window_start: datetime | None = None
    window_end: datetime | None = None
