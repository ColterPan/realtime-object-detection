"""Detection history and aggregate statistics.

Every query here is bounded. An unpaginated `SELECT * FROM detections` is fine
on day one and a table scan returning hundreds of thousands of rows on day
ninety; the limits are in place from the start rather than added after the first
incident.

Aggregation runs in Postgres, not Python. Pulling rows out to count them in the
application would transfer the entire dataset over the wire to compute a number
the database can produce directly from an index.
"""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Query
from sqlalchemy import Select, func, select

from app.core.logging_config import get_logger
from app.models import database as db
from app.models.schemas import (
    ClassCount,
    DetectionHistoryItem,
    ErrorResponse,
    PaginatedHistory,
    StatisticsResponse,
    TimeSeriesPoint,
)
from app.utils.exceptions import ResourceNotFoundError, ValidationError

logger = get_logger(__name__)
router = APIRouter(tags=["history"])

MAX_PAGE_SIZE = 100
MAX_WINDOW_DAYS = 365
TOP_CLASSES_LIMIT = 15

GroupBy = Literal["hour", "day", "week"]


@router.get(
    "/detections",
    response_model=PaginatedHistory,
    summary="List detection history",
)
async def list_detections(
    session: db.AsyncSessionDep,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=MAX_PAGE_SIZE),
    source_type: str | None = Query(default=None, pattern="^(image|video|webcam)$"),
    class_name: str | None = Query(default=None, max_length=64),
    request_id: uuid.UUID | None = Query(
        default=None,
        description="Exact match on the request_id returned by a detect call.",
    ),
    min_objects: int | None = Query(default=None, ge=0),
    start_date: datetime | None = None,
    end_date: datetime | None = None,
) -> PaginatedHistory:
    """Paginated, filterable history, newest first.

    `page_size` is capped server-side. A client asking for 10,000 rows gets 100
    -- the cap is not negotiable, because the cost is ours, not theirs.
    """
    _validate_window(start_date, end_date)

    query = select(db.Detection)
    query = _apply_filters(
        query, source_type, class_name, min_objects, start_date, end_date, request_id
    )

    # Count over the same filtered subquery, so the total always matches the
    # rows actually being paged through.
    count_query = select(func.count()).select_from(query.subquery())
    total_count = int((await session.execute(count_query)).scalar_one())

    rows = (
        (
            await session.execute(
                query.order_by(db.Detection.created_at.desc())
                .offset((page - 1) * page_size)
                .limit(page_size)
            )
        )
        .scalars()
        .all()
    )

    return PaginatedHistory(
        total_count=total_count,
        page=page,
        page_size=page_size,
        total_pages=max(1, math.ceil(total_count / page_size)),
        items=[
            DetectionHistoryItem(
                id=row.id,
                request_id=row.request_id,
                source_type=row.source_type,
                model_name=row.model_name,
                objects_detected=row.objects_detected,
                processing_time_ms=row.processing_time_ms,
                image_width=row.image_width,
                image_height=row.image_height,
                status=row.status,
                created_at=row.created_at,
            )
            for row in rows
        ],
    )


@router.get(
    "/detections/{detection_id}",
    summary="Fetch one detection in full",
    responses={404: {"model": ErrorResponse}},
)
async def get_detection(
    detection_id: uuid.UUID, session: db.AsyncSessionDep
) -> dict[str, object]:
    """Return the stored detection, including its full JSONB payload.

    This is where the JSONB column earns its place: the exact original response
    replays without reconstructing it from the normalised rows.
    """
    row = (
        await session.execute(select(db.Detection).where(db.Detection.id == detection_id))
    ).scalar_one_or_none()

    if row is None:
        raise ResourceNotFoundError(
            f"no detection with id {detection_id}", detection_id=str(detection_id)
        )

    return {
        "id": str(row.id),
        "request_id": str(row.request_id),
        "source_type": row.source_type,
        "model_name": row.model_name,
        "confidence_threshold": row.confidence_threshold,
        "iou_threshold": row.iou_threshold,
        "processing_time_ms": row.processing_time_ms,
        "queue_wait_ms": row.queue_wait_ms,
        "objects_detected": row.objects_detected,
        "image_width": row.image_width,
        "image_height": row.image_height,
        "status": row.status,
        "created_at": row.created_at.isoformat(),
        **row.detection_data,
    }


@router.delete(
    "/detections/{detection_id}",
    status_code=204,
    summary="Delete a detection",
    responses={404: {"model": ErrorResponse}},
)
async def delete_detection(detection_id: uuid.UUID, session: db.AsyncSessionDep) -> None:
    """Delete a detection and its objects.

    Present for GDPR-style erasure. The FK is ON DELETE CASCADE, so the
    normalised child rows go with it rather than being orphaned.
    """
    row = (
        await session.execute(select(db.Detection).where(db.Detection.id == detection_id))
    ).scalar_one_or_none()

    if row is None:
        raise ResourceNotFoundError(f"no detection with id {detection_id}")

    await session.delete(row)
    logger.info("detection deleted", detection_id=str(detection_id))


@router.get(
    "/statistics",
    response_model=StatisticsResponse,
    summary="Aggregate detection statistics",
)
async def statistics(
    session: db.AsyncSessionDep,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    group_by: GroupBy = Query(default="day"),
) -> StatisticsResponse:
    """Aggregates over a time window, defaulting to the last 7 days.

    Percentiles come from `percentile_cont`, computed in Postgres. A mean alone
    would hide the tail, and the tail is what the latency SLO is about.
    """
    if end_date is None:
        end_date = datetime.now(UTC)
    if start_date is None:
        start_date = end_date - timedelta(days=7)
    _validate_window(start_date, end_date)

    window = [
        db.Detection.created_at >= start_date,
        db.Detection.created_at <= end_date,
    ]

    totals = (
        await session.execute(
            select(
                func.count(db.Detection.id),
                func.coalesce(func.sum(db.Detection.objects_detected), 0),
                func.coalesce(func.avg(db.Detection.processing_time_ms), 0.0),
                func.coalesce(
                    func.percentile_cont(0.95).within_group(
                        db.Detection.processing_time_ms
                    ),
                    0.0,
                ),
                func.count(db.Detection.id).filter(db.Detection.status == "success"),
            ).where(*window)
        )
    ).one()

    total_detections, total_objects, avg_latency, p95_latency, successes = totals

    class_rows = (
        await session.execute(
            select(
                db.DetectedObject.class_name,
                # Labelled object_count, NOT "count": SQLAlchemy Row is
                # tuple-like and already has a .count() method, so
                # row.count would silently return the METHOD rather than
                # this column. mypy caught it; the symptom would have been
                # nonsense percentages, not an error.
                func.count(db.DetectedObject.id).label("object_count"),
            )
            .join(db.Detection, db.DetectedObject.detection_id == db.Detection.id)
            .where(*window)
            .group_by(db.DetectedObject.class_name)
            .order_by(func.count(db.DetectedObject.id).desc())
            .limit(TOP_CLASSES_LIMIT)
        )
    ).all()

    # Both totals come from ONE pass over the same join, because they must agree
    # with each other and with class_rows above.
    distinct_classes, all_objects = (
        await session.execute(
            select(
                func.count(func.distinct(db.DetectedObject.class_name)),
                func.count(db.DetectedObject.id),
            )
            .join(db.Detection, db.DetectedObject.detection_id == db.Detection.id)
            .where(*window)
        )
    ).one()

    unique_classes = int(distinct_classes)

    # Denominator is EVERY object in the window, not just the ones in the top-N
    # slice. Dividing by the slice total made the percentages always sum to 100
    # and overstated each class: with 30 classes present, a "person: 40%" really
    # meant 40% of the top ten. Readers assume "40% of everything detected", so
    # that is now what it means. The column may legitimately sum to less than
    # 100 -- that is the tail, and it is information, not an error.
    object_total = int(all_objects) or 1

    # date_trunc buckets in the database rather than in Python, so only the
    # bucketed rows cross the wire.
    bucket = func.date_trunc(group_by, db.Detection.created_at).label("bucket")
    series_rows = (
        await session.execute(
            select(
                bucket,
                func.count(db.Detection.id),
                func.coalesce(func.avg(db.Detection.processing_time_ms), 0.0),
            )
            .where(*window)
            .group_by(bucket)
            .order_by(bucket)
        )
    ).all()

    return StatisticsResponse(
        total_detections=int(total_detections),
        total_objects=int(total_objects),
        unique_classes=unique_classes,
        avg_latency_ms=round(float(avg_latency), 2),
        p95_latency_ms=round(float(p95_latency), 2),
        success_rate=(
            round(int(successes) / int(total_detections), 4) if total_detections else 1.0
        ),
        top_classes=[
            ClassCount(
                class_name=row.class_name,
                count=int(row.object_count),
                percentage=round(int(row.object_count) / object_total * 100, 2),
            )
            for row in class_rows
        ],
        time_series=[
            TimeSeriesPoint(
                timestamp=row[0],
                count=int(row[1]),
                avg_latency_ms=round(float(row[2]), 2),
            )
            for row in series_rows
        ],
        window_start=start_date,
        window_end=end_date,
    )


def _apply_filters(
    query: Select,
    source_type: str | None,
    class_name: str | None,
    min_objects: int | None,
    start_date: datetime | None,
    end_date: datetime | None,
    request_id: uuid.UUID | None = None,
) -> Select:
    if request_id is not None:
        # Exact lookup. A caller that holds a request_id from a detect response
        # can find its own row without paging through everyone else's, which is
        # otherwise racy under concurrent writes.
        query = query.where(db.Detection.request_id == request_id)
    if source_type:
        query = query.where(db.Detection.source_type == source_type)
    if min_objects is not None:
        query = query.where(db.Detection.objects_detected >= min_objects)
    if start_date:
        query = query.where(db.Detection.created_at >= start_date)
    if end_date:
        query = query.where(db.Detection.created_at <= end_date)
    if class_name:
        # EXISTS rather than a JOIN: a detection containing three people would
        # otherwise appear three times in the results.
        query = query.where(
            select(db.DetectedObject.id)
            .where(
                db.DetectedObject.detection_id == db.Detection.id,
                db.DetectedObject.class_name == class_name,
            )
            .exists()
        )
    return query


def _validate_window(start: datetime | None, end: datetime | None) -> None:
    """Reject inverted or absurdly wide windows before they reach the database."""
    if start and end:
        if start > end:
            raise ValidationError("start_date must be before end_date")
        if (end - start) > timedelta(days=MAX_WINDOW_DAYS):
            raise ValidationError(f"time window cannot exceed {MAX_WINDOW_DAYS} days")
