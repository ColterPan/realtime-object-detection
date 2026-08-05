"""Asynchronous video detection endpoints.

Video is accepted, queued, and processed out-of-band. The client gets 202 with
a task id immediately and polls for progress. Doing this inline would hold an
HTTP connection open for minutes and consume the bounded inference slots that
interactive image requests depend on.
"""

from __future__ import annotations

import uuid
from typing import Any

from celery.result import AsyncResult
from fastapi import APIRouter, File, Form, UploadFile, status

from app.api.dependencies import SettingsDep
from app.core.logging_config import get_logger
from app.models.schemas import (
    ErrorResponse,
    VideoProgressResponse,
    VideoSubmissionResponse,
)
from app.utils.exceptions import ResourceNotFoundError, ValidationError
from app.utils.validators import (
    ALLOWED_VIDEO_EXTENSIONS,
    build_storage_path,
    enforce_size_limit,
    validate_extension,
    verify_magic_bytes,
)
from app.workers.celery_app import celery_app
from app.workers.tasks import detect_video_task

logger = get_logger(__name__)
router = APIRouter(tags=["video"])

# Read in chunks so a large upload is never fully buffered before the size cap
# is checked, and so it streams to disk rather than sitting in memory.
CHUNK_BYTES = 4 * 1024 * 1024
MAGIC_PROBE_BYTES = 64


@router.post(
    "/detect/video",
    response_model=VideoSubmissionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a video for detection",
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse, "description": "File too large"},
        415: {"model": ErrorResponse, "description": "Unsupported media type"},
    },
)
async def detect_video(
    settings: SettingsDep,
    video: UploadFile = File(description="Video file (mp4, avi, mov, mkv, webm)"),
    confidence_threshold: float | None = Form(default=None, ge=0.0, le=1.0),
    iou_threshold: float | None = Form(default=None, ge=0.0, le=1.0),
    skip_frames: int = Form(default=5, ge=1, le=100),
) -> VideoSubmissionResponse:
    """Accept a video and queue it for processing.

    Returns 202 with a task id. Poll `/detect/video/{task_id}/progress` for
    status and `/detect/video/{task_id}/result` for the finished analysis.

    `skip_frames` trades detail for time: at 5, a 30fps video is sampled at
    6fps, which cuts processing to a fifth while losing almost nothing --
    consecutive frames are near-identical for detection purposes.
    """
    suffix = validate_extension(video.filename or "", ALLOWED_VIDEO_EXTENSIONS)
    destination = build_storage_path(settings.upload_dir, suffix)

    total = 0
    header = b""
    try:
        with destination.open("wb") as handle:
            while chunk := await video.read(CHUNK_BYTES):
                if not header:
                    header = chunk[:MAGIC_PROBE_BYTES]
                    # Check the signature on the FIRST chunk, before writing
                    # potentially hundreds of MB of something that is not a video.
                    verify_magic_bytes(header, expect_video=True)

                total += len(chunk)
                enforce_size_limit(total, settings.max_upload_bytes)
                handle.write(chunk)

        if total == 0:
            raise ValidationError("uploaded file is empty")
    except Exception:
        # Never leave a partial file behind on any failure path.
        destination.unlink(missing_ok=True)
        raise

    task = detect_video_task.delay(
        video_path=str(destination),
        confidence_threshold=(
            confidence_threshold
            if confidence_threshold is not None
            else settings.default_confidence_threshold
        ),
        iou_threshold=(
            iou_threshold if iou_threshold is not None else settings.default_iou_threshold
        ),
        skip_frames=skip_frames,
    )

    logger.info(
        "video queued",
        task_id=task.id,
        bytes=total,
        skip_frames=skip_frames,
        suffix=suffix,
    )

    return VideoSubmissionResponse(
        task_id=uuid.UUID(task.id),
        status="queued",
        size_bytes=total,
        skip_frames=skip_frames,
        progress_url=f"{settings.api_v1_prefix}/detect/video/{task.id}/progress",
        result_url=f"{settings.api_v1_prefix}/detect/video/{task.id}/result",
    )


@router.get(
    "/detect/video/{task_id}/progress",
    response_model=VideoProgressResponse,
    summary="Poll video processing progress",
)
async def video_progress(task_id: str) -> VideoProgressResponse:
    """Report task state.

    Celery reports an unknown task id as PENDING -- it cannot distinguish "not
    started yet" from "never existed", because there is no record either way.
    That is surfaced honestly rather than being reported as a definite 404.
    """
    result = _get_result(task_id)
    info: dict[str, Any] = result.info if isinstance(result.info, dict) else {}

    # Once a task finishes, Celery replaces the PROGRESS meta with the result
    # payload -- which has no `frames_total`, so a naive read reports 0/0 at
    # 100%. On success the real counts come from the result instead.
    if result.successful():
        processed = int(info.get("frames_processed", 0))
        elapsed = float(info.get("processing", {}).get("elapsed_seconds", 0.0))
        return VideoProgressResponse(
            task_id=task_id,
            state=result.state,
            percent=100.0,
            frames_processed=processed,
            frames_total=processed,
            elapsed_seconds=elapsed,
            estimated_remaining_seconds=0.0,
            ready=True,
            failed=False,
        )

    return VideoProgressResponse(
        task_id=task_id,
        state=result.state,
        percent=float(info.get("percent", 0.0)),
        frames_processed=int(info.get("frames_processed", 0)),
        frames_total=int(info.get("frames_total", 0)),
        elapsed_seconds=float(info.get("elapsed_seconds", 0.0)),
        estimated_remaining_seconds=info.get("estimated_remaining_seconds"),
        ready=result.ready(),
        failed=result.failed(),
    )


@router.get(
    "/detect/video/{task_id}/result",
    summary="Fetch the finished analysis",
    responses={
        404: {"model": ErrorResponse, "description": "Unknown or expired task"},
        409: {"model": ErrorResponse, "description": "Still processing"},
    },
)
async def video_result(task_id: str) -> dict[str, Any]:
    """Return the completed analysis, or explain why it is not available."""
    result = _get_result(task_id)

    if result.failed():
        raise ResourceNotFoundError(
            "Video processing failed. See server logs for the request id.",
            task_id=task_id,
        )
    if not result.ready():
        # 409 rather than 404: the task exists, it is simply not finished. A 404
        # would tell a polling client to give up.
        raise ValidationError(
            "Result is not ready yet; poll the progress endpoint.",
            task_id=task_id,
        )

    payload: dict[str, Any] = result.get()
    payload["task_id"] = task_id
    return payload


def _get_result(task_id: str) -> AsyncResult:
    """Look up a task, rejecting malformed ids before touching the broker."""
    try:
        uuid.UUID(task_id)
    except ValueError as exc:
        raise ValidationError(f"malformed task id: {task_id!r}") from exc
    return AsyncResult(task_id, app=celery_app)
