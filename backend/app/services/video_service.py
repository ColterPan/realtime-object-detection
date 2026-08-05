"""Video decoding and frame sampling.

Pure-ish processing logic, deliberately separate from the Celery task so it can
be tested without a broker.

Frame sampling is the central design decision. A 60-second 30fps clip is 1800
frames; at ~80ms each that is 2.4 minutes of CPU. Sampling every Nth frame cuts
that proportionally, and for object detection the loss is small -- consecutive
frames are near-identical, so the marginal information in frame N+1 given frame
N is tiny. `skip_frames=5` gives 6fps effective sampling, which is plenty to
answer "what appeared in this video and when".
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from app.core.logging_config import get_logger
from app.ml.types import Detection
from app.utils.exceptions import ImageProcessingError

logger = get_logger(__name__)

# Guard against absurd inputs before spending any real work on them.
MAX_FRAMES = 200_000
MAX_DURATION_SECONDS = 3600


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    frame_count: int
    fps: float
    width: int
    height: int

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


@dataclass(slots=True)
class ObjectTimeline:
    """When a class appeared, and how often.

    The useful summary for a video: not 40,000 individual boxes but "a person
    was visible from 0:03 to 0:47 across 210 sampled frames".
    """

    first_frame: int
    last_frame: int
    total_detections: int
    max_confidence: float
    frames_present: int = 0

    def to_dict(self, fps: float) -> dict[str, float | int]:
        return {
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "first_seen_seconds": round(self.first_frame / fps, 2) if fps > 0 else 0.0,
            "last_seen_seconds": round(self.last_frame / fps, 2) if fps > 0 else 0.0,
            "total_detections": self.total_detections,
            "frames_present": self.frames_present,
            "max_confidence": round(self.max_confidence, 4),
        }


@dataclass(slots=True)
class FrameResult:
    frame_number: int
    timestamp_seconds: float
    detections: tuple[Detection, ...]


@dataclass(slots=True)
class VideoAnalysis:
    metadata: VideoMetadata
    frames_processed: int
    frames: list[FrameResult] = field(default_factory=list)
    timelines: dict[str, ObjectTimeline] = field(default_factory=dict)

    @property
    def total_detections(self) -> int:
        return sum(len(frame.detections) for frame in self.frames)


def probe_video(path: Path) -> VideoMetadata:
    """Read metadata without decoding frames.

    Cheap, and it lets an obviously-bad file be rejected before a worker commits
    to processing it.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ImageProcessingError(
                "video could not be opened; the file may be corrupt or use an "
                "unsupported codec"
            )

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()

    # Some containers report nonsense (0 or negative) rather than failing.
    if frame_count <= 0 or width <= 0 or height <= 0:
        raise ImageProcessingError(
            f"video reports invalid dimensions: {width}x{height}, {frame_count} frames"
        )
    if fps <= 0 or fps > 1000:
        logger.warning("implausible fps %.2f; assuming 30", fps)
        fps = 30.0
    if frame_count > MAX_FRAMES:
        raise ImageProcessingError(
            f"video has {frame_count} frames; the limit is {MAX_FRAMES}"
        )
    if frame_count / fps > MAX_DURATION_SECONDS:
        raise ImageProcessingError(
            f"video is {frame_count / fps:.0f}s long; the limit is "
            f"{MAX_DURATION_SECONDS}s"
        )

    return VideoMetadata(frame_count=frame_count, fps=fps, width=width, height=height)


def iter_sampled_frames(path: Path, skip_frames: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield every `skip_frames`-th frame as (frame_number, BGR array).

    Sequential reads with a modulo filter, NOT `CAP_PROP_POS_FRAMES` seeking.
    Seeking looks more direct but on many codecs it snaps to the nearest
    keyframe, so requested and returned frame numbers silently diverge -- and
    for long-GOP encodes it is also slower than just decoding through.
    """
    if skip_frames < 1:
        raise ValueError(f"skip_frames must be >= 1, got {skip_frames}")

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ImageProcessingError("video could not be opened for reading")

        frame_number = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_number % skip_frames == 0:
                yield frame_number, frame
            frame_number += 1
    finally:
        capture.release()


def analyse_video(
    path: Path,
    detect: Callable[[np.ndarray], tuple[Detection, ...]],
    skip_frames: int = 5,
    on_progress: Callable[[int, int], None] | None = None,
    progress_every: int = 10,
) -> VideoAnalysis:
    """Run detection over sampled frames and build the timelines.

    `detect` is injected rather than imported so this is testable with a stub
    and so the caller controls which detector instance is used.

    `on_progress` is called every `progress_every` sampled frames. Reporting on
    every frame would mean a Redis write per inference, which measurably slows
    the job it is trying to describe.
    """
    metadata = probe_video(path)
    expected_samples = max(1, metadata.frame_count // skip_frames)

    analysis = VideoAnalysis(metadata=metadata, frames_processed=0)

    for index, (frame_number, frame) in enumerate(iter_sampled_frames(path, skip_frames)):
        detections = detect(frame)
        analysis.frames.append(
            FrameResult(
                frame_number=frame_number,
                timestamp_seconds=round(frame_number / metadata.fps, 3),
                detections=detections,
            )
        )
        analysis.frames_processed += 1

        _update_timelines(analysis.timelines, frame_number, detections)

        if on_progress and index % progress_every == 0:
            on_progress(analysis.frames_processed, expected_samples)

    if on_progress:
        on_progress(analysis.frames_processed, analysis.frames_processed)

    return analysis


def _update_timelines(
    timelines: dict[str, ObjectTimeline],
    frame_number: int,
    detections: tuple[Detection, ...],
) -> None:
    """Fold one frame's detections into the running per-class timelines."""
    seen_this_frame: set[str] = set()

    for detection in detections:
        name = detection.class_name
        existing = timelines.get(name)

        if existing is None:
            timelines[name] = ObjectTimeline(
                first_frame=frame_number,
                last_frame=frame_number,
                total_detections=1,
                max_confidence=detection.confidence,
                frames_present=1,
            )
            seen_this_frame.add(name)
            continue

        existing.last_frame = frame_number
        existing.total_detections += 1
        existing.max_confidence = max(existing.max_confidence, detection.confidence)
        # frames_present counts FRAMES, not detections: three people in one
        # frame is one frame of presence, not three.
        if name not in seen_this_frame:
            existing.frames_present += 1
            seen_this_frame.add(name)


def summarise(analysis: VideoAnalysis) -> dict[str, object]:
    """Build the JSON-serialisable result payload."""
    fps = analysis.metadata.fps
    return {
        "video": {
            "frame_count": analysis.metadata.frame_count,
            "fps": round(fps, 3),
            "width": analysis.metadata.width,
            "height": analysis.metadata.height,
            "duration_seconds": round(analysis.metadata.duration_seconds, 2),
        },
        "frames_processed": analysis.frames_processed,
        "total_detections": analysis.total_detections,
        "unique_classes": len(analysis.timelines),
        "object_timeline": {
            name: timeline.to_dict(fps)
            for name, timeline in sorted(
                analysis.timelines.items(),
                key=lambda kv: -kv[1].total_detections,
            )
        },
    }
