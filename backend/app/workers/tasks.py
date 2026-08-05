"""Celery tasks.

The detector is a module-level singleton, created lazily on first use and then
reused for the life of the worker process. Loading it per task would add ~120ms
to every job and, worse, allocate a fresh ONNX memory arena each time.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from celery import Task

from app.core.config import get_settings
from app.core.logging_config import configure_logging, get_logger
from app.ml.detector import OnnxYoloDetector
from app.ml.types import Detection
from app.services.video_service import analyse_video, summarise
from app.utils.exceptions import DetectionError
from app.workers.celery_app import celery_app

logger = get_logger(__name__)

_detector: OnnxYoloDetector | None = None


def get_worker_detector() -> OnnxYoloDetector:
    """Lazily construct the worker's own detector.

    Not built at import time: that would make every `celery inspect` call and
    every module import pay a model load, and would fail the whole worker
    startup if the model were briefly unavailable.
    """
    global _detector
    if _detector is None:
        settings = get_settings()
        configure_logging(settings.log_level, settings.log_format)
        _detector = OnnxYoloDetector(
            model_path=settings.default_model_path,
            name=settings.default_model,
            input_size=settings.model_input_size,
            intra_op_threads=settings.ort_intra_op_threads,
            inter_op_threads=settings.ort_inter_op_threads,
        )
        logger.info("worker detector ready", model=_detector.name)
    return _detector


@celery_app.task(bind=True, name="detect_video")
def detect_video_task(
    self: Task,
    video_path: str,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    skip_frames: int = 5,
    delete_source: bool = True,
) -> dict[str, Any]:
    """Detect objects across a video's sampled frames.

    Progress is published via `update_state` so the API's progress endpoint can
    read it without the worker and API sharing anything but Redis.
    """
    path = Path(video_path)
    started = time.perf_counter()

    logger.info(
        "video task started",
        task_id=self.request.id,
        skip_frames=skip_frames,
        path=path.name,
    )

    try:
        if not path.is_file():
            raise DetectionError(f"video file not found: {path.name}")

        detector = get_worker_detector()

        def detect(frame: np.ndarray) -> tuple[Detection, ...]:
            return detector.detect(
                frame,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
            ).detections

        def report(processed: int, total: int) -> None:
            elapsed = time.perf_counter() - started
            rate = processed / elapsed if elapsed > 0 else 0
            remaining = (total - processed) / rate if rate > 0 else None
            self.update_state(
                state="PROGRESS",
                meta={
                    "frames_processed": processed,
                    "frames_total": total,
                    "percent": round(processed / total * 100, 1) if total else 0.0,
                    "elapsed_seconds": round(elapsed, 1),
                    "estimated_remaining_seconds": (
                        round(remaining, 1) if remaining is not None else None
                    ),
                },
            )

        analysis = analyse_video(
            path=path,
            detect=detect,
            skip_frames=skip_frames,
            on_progress=report,
        )

        elapsed = time.perf_counter() - started
        result = summarise(analysis)
        result["processing"] = {
            "elapsed_seconds": round(elapsed, 2),
            "frames_per_second": round(analysis.frames_processed / elapsed, 2)
            if elapsed > 0
            else 0.0,
            "model": detector.name,
            "confidence_threshold": confidence_threshold,
            "iou_threshold": iou_threshold,
            "skip_frames": skip_frames,
        }

        logger.info(
            "video task completed",
            task_id=self.request.id,
            frames=analysis.frames_processed,
            detections=analysis.total_detections,
            elapsed_seconds=round(elapsed, 1),
        )
        return result

    except Exception:
        logger.exception("video task failed", task_id=self.request.id)
        raise
    finally:
        # Uploads are temporary by design; leaving them would fill the volume
        # one video at a time.
        if delete_source and path.is_file():
            try:
                path.unlink()
            except OSError as exc:
                logger.warning("could not delete %s: %s", path.name, exc)
