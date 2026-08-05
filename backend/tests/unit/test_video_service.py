"""Unit tests for video decoding, frame sampling, and timeline building.

Videos are synthesised in-test with cv2.VideoWriter rather than committed as
fixtures: a real .mp4 would be megabytes in git, and generating one lets each
test control frame count, fps, and content exactly.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.ml.types import BoundingBox, Detection
from app.services.video_service import (
    ObjectTimeline,
    _update_timelines,
    analyse_video,
    iter_sampled_frames,
    probe_video,
    summarise,
)
from app.utils.exceptions import ImageProcessingError


def write_video(
    path: Path, frames: int = 30, fps: float = 30.0, size: tuple[int, int] = (64, 48)
) -> Path:
    """Write a small synthetic video. Returns the path."""
    width, height = size
    # mp4v is available in every opencv-python build; avc1/H264 is not.
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened(), "could not open VideoWriter"
    try:
        for i in range(frames):
            frame = np.full((height, width, 3), i % 256, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def detection(name: str, class_id: int = 0, confidence: float = 0.9) -> Detection:
    return Detection(class_id, name, confidence, BoundingBox(0.0, 0.0, 10.0, 10.0))


class TestProbeVideo:
    def test_reads_metadata(self, tmp_path: Path) -> None:
        path = write_video(tmp_path / "clip.mp4", frames=45, fps=15.0, size=(80, 60))
        metadata = probe_video(path)

        assert metadata.frame_count == 45
        assert metadata.fps == pytest.approx(15.0, abs=0.1)
        assert metadata.width == 80
        assert metadata.height == 60
        assert metadata.duration_seconds == pytest.approx(3.0, abs=0.1)

    def test_rejects_a_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ImageProcessingError, match="could not be opened"):
            probe_video(tmp_path / "nope.mp4")

    def test_rejects_a_non_video(self, tmp_path: Path) -> None:
        path = tmp_path / "fake.mp4"
        path.write_bytes(b"this is definitely not a video" * 10)
        with pytest.raises(ImageProcessingError):
            probe_video(path)


class TestFrameSampling:
    def test_samples_every_nth_frame(self, tmp_path: Path) -> None:
        path = write_video(tmp_path / "clip.mp4", frames=30)
        numbers = [n for n, _ in iter_sampled_frames(path, skip_frames=5)]
        assert numbers == [0, 5, 10, 15, 20, 25]

    def test_skip_of_one_yields_every_frame(self, tmp_path: Path) -> None:
        path = write_video(tmp_path / "clip.mp4", frames=12)
        assert len(list(iter_sampled_frames(path, skip_frames=1))) == 12

    def test_yields_decodable_bgr_frames(self, tmp_path: Path) -> None:
        path = write_video(tmp_path / "clip.mp4", frames=6, size=(64, 48))
        _, frame = next(iter_sampled_frames(path, skip_frames=1))
        assert frame.shape == (48, 64, 3)
        assert frame.dtype == np.uint8

    def test_rejects_invalid_skip(self, tmp_path: Path) -> None:
        path = write_video(tmp_path / "clip.mp4", frames=4)
        with pytest.raises(ValueError, match="skip_frames must be"):
            list(iter_sampled_frames(path, skip_frames=0))

    def test_releases_the_capture_even_when_abandoned(self, tmp_path: Path) -> None:
        """The generator is often not exhausted; the finally block must still
        release the handle, or Windows keeps the file locked."""
        path = write_video(tmp_path / "clip.mp4", frames=30)
        generator = iter_sampled_frames(path, skip_frames=1)
        next(generator)
        generator.close()
        path.unlink()  # would raise PermissionError on Windows if still open


class TestTimelines:
    def test_records_first_and_last_appearance(self) -> None:
        timelines: dict[str, ObjectTimeline] = {}
        _update_timelines(timelines, 10, (detection("person"),))
        _update_timelines(timelines, 50, (detection("person"),))
        _update_timelines(timelines, 90, (detection("person"),))

        assert timelines["person"].first_frame == 10
        assert timelines["person"].last_frame == 90
        assert timelines["person"].total_detections == 3

    def test_frames_present_counts_frames_not_detections(self) -> None:
        """Three people in one frame is ONE frame of presence, not three."""
        timelines: dict[str, ObjectTimeline] = {}
        _update_timelines(timelines, 0, (detection("person"),))
        _update_timelines(
            timelines, 5, (detection("person"), detection("person"), detection("person"))
        )

        assert timelines["person"].total_detections == 4
        assert timelines["person"].frames_present == 2

    def test_tracks_max_confidence(self) -> None:
        timelines: dict[str, ObjectTimeline] = {}
        _update_timelines(timelines, 0, (detection("car", confidence=0.4),))
        _update_timelines(timelines, 5, (detection("car", confidence=0.95),))
        _update_timelines(timelines, 10, (detection("car", confidence=0.6),))

        assert timelines["car"].max_confidence == pytest.approx(0.95)

    def test_tracks_classes_independently(self) -> None:
        timelines: dict[str, ObjectTimeline] = {}
        _update_timelines(timelines, 0, (detection("person"),))
        _update_timelines(timelines, 20, (detection("car", class_id=2),))

        assert timelines["person"].first_frame == 0
        assert timelines["car"].first_frame == 20
        assert set(timelines) == {"person", "car"}

    def test_converts_frames_to_seconds(self) -> None:
        timeline = ObjectTimeline(
            first_frame=30,
            last_frame=90,
            total_detections=5,
            max_confidence=0.8,
            frames_present=5,
        )
        payload = timeline.to_dict(fps=30.0)
        assert payload["first_seen_seconds"] == pytest.approx(1.0)
        assert payload["last_seen_seconds"] == pytest.approx(3.0)


class TestAnalyseVideo:
    def test_runs_detection_over_sampled_frames(self, tmp_path: Path) -> None:
        path = write_video(tmp_path / "clip.mp4", frames=30)
        calls: list[int] = []

        def detect(frame: np.ndarray) -> tuple[Detection, ...]:
            calls.append(len(calls))
            return (detection("person"),)

        analysis = analyse_video(path, detect, skip_frames=5)

        assert analysis.frames_processed == 6
        assert len(calls) == 6
        assert analysis.total_detections == 6

    def test_reports_progress(self, tmp_path: Path) -> None:
        path = write_video(tmp_path / "clip.mp4", frames=60)
        updates: list[tuple[int, int]] = []

        analyse_video(
            path,
            lambda _frame: (),
            skip_frames=2,
            on_progress=lambda done, total: updates.append((done, total)),
            progress_every=5,
        )

        assert updates, "expected at least one progress callback"
        # The final callback must report completion, or a client polling
        # progress would sit at 90-something percent forever.
        assert updates[-1][0] == updates[-1][1]

    def test_handles_a_video_with_no_detections(self, tmp_path: Path) -> None:
        path = write_video(tmp_path / "clip.mp4", frames=10)
        analysis = analyse_video(path, lambda _frame: (), skip_frames=1)

        assert analysis.frames_processed == 10
        assert analysis.total_detections == 0
        assert analysis.timelines == {}

    def test_summary_is_json_serialisable_and_ordered(self, tmp_path: Path) -> None:
        import json

        path = write_video(tmp_path / "clip.mp4", frames=20, fps=10.0)

        def detect(frame: np.ndarray) -> tuple[Detection, ...]:
            # More cars than people, so ordering by count is observable.
            return (detection("car", 2), detection("car", 2), detection("person", 0))

        payload = summarise(analyse_video(path, detect, skip_frames=2))

        assert json.dumps(payload)  # must not raise
        assert payload["frames_processed"] == 10
        assert payload["total_detections"] == 30
        assert payload["unique_classes"] == 2
        assert list(payload["object_timeline"]) == ["car", "person"]
        assert payload["video"]["fps"] == pytest.approx(10.0, abs=0.1)
