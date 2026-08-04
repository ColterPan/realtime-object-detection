"""Unit tests for YOLOv8 output decoding, class-aware NMS, and box rescaling.

The round-trip test (letterbox -> scale_boxes) is the single most valuable case
here: it is the only one that catches an inverted or off-by-a-pad coordinate
transform, which otherwise ships as boxes that look plausible but sit slightly
off every object.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.ml.postprocessing import (
    cxcywh_to_xyxy,
    decode_predictions,
    non_max_suppression,
    postprocess,
    scale_boxes,
)
from app.ml.preprocessing import letterbox
from app.ml.types import LetterboxTransform

NUM_CLASSES = 80
NUM_ANCHORS = 8400


def make_raw_output(
    boxes_cxcywh: list[tuple[float, float, float, float]],
    class_ids: list[int],
    scores: list[float],
    num_anchors: int = NUM_ANCHORS,
) -> np.ndarray:
    """Build a synthetic (1, 84, N) model output with known contents."""
    output = np.zeros((1, 4 + NUM_CLASSES, num_anchors), dtype=np.float32)
    for i, (box, class_id, score) in enumerate(
        zip(boxes_cxcywh, class_ids, scores, strict=True)
    ):
        output[0, 0:4, i] = box
        output[0, 4 + class_id, i] = score
    return output


class TestCxcywhToXyxy:
    def test_converts_a_centred_box(self) -> None:
        result = cxcywh_to_xyxy(np.array([[100.0, 100.0, 50.0, 40.0]], dtype=np.float32))
        np.testing.assert_allclose(result[0], [75.0, 80.0, 125.0, 120.0])

    def test_handles_empty_input(self) -> None:
        assert cxcywh_to_xyxy(np.empty((0, 4), dtype=np.float32)).shape == (0, 4)

    def test_is_vectorised_over_many_boxes(self) -> None:
        boxes = np.tile(np.array([[10.0, 10.0, 4.0, 6.0]], dtype=np.float32), (500, 1))
        result = cxcywh_to_xyxy(boxes)
        assert result.shape == (500, 4)
        np.testing.assert_allclose(result[0], [8.0, 7.0, 12.0, 13.0])


class TestDecodePredictions:
    def test_extracts_a_single_confident_box(self) -> None:
        raw = make_raw_output([(320.0, 320.0, 100.0, 200.0)], [0], [0.9])
        boxes, scores, class_ids = decode_predictions(raw, confidence_threshold=0.25)
        assert len(boxes) == 1
        assert class_ids[0] == 0
        assert scores[0] == pytest.approx(0.9)
        np.testing.assert_allclose(boxes[0], [270.0, 220.0, 370.0, 420.0])

    def test_filters_below_threshold(self) -> None:
        raw = make_raw_output(
            [(100.0, 100.0, 50.0, 50.0), (200.0, 200.0, 50.0, 50.0)],
            [0, 1],
            [0.9, 0.1],
        )
        _, scores, _ = decode_predictions(raw, confidence_threshold=0.25)
        assert len(scores) == 1
        assert scores[0] == pytest.approx(0.9)

    def test_returns_empty_when_nothing_passes(self) -> None:
        raw = make_raw_output([(100.0, 100.0, 50.0, 50.0)], [0], [0.05])
        boxes, scores, class_ids = decode_predictions(raw, confidence_threshold=0.25)
        assert boxes.shape == (0, 4)
        assert len(scores) == 0
        assert len(class_ids) == 0

    def test_picks_the_argmax_class(self) -> None:
        raw = np.zeros((1, 4 + NUM_CLASSES, 10), dtype=np.float32)
        raw[0, 0:4, 0] = (100.0, 100.0, 20.0, 20.0)
        raw[0, 4 + 5, 0] = 0.3
        raw[0, 4 + 17, 0] = 0.8  # highest -> should win
        raw[0, 4 + 40, 0] = 0.5
        _, scores, class_ids = decode_predictions(raw, confidence_threshold=0.25)
        assert class_ids[0] == 17
        assert scores[0] == pytest.approx(0.8)

    def test_accepts_output_with_or_without_batch_dim(self) -> None:
        raw = make_raw_output([(100.0, 100.0, 20.0, 20.0)], [3], [0.7])
        with_batch, _, _ = decode_predictions(raw, 0.25)
        without_batch, _, _ = decode_predictions(raw[0], 0.25)
        np.testing.assert_array_equal(with_batch, without_batch)

    def test_does_not_apply_objectness(self) -> None:
        """YOLOv8 has no objectness row (that was v5).

        If someone reintroduces an objectness multiply, a 0.9 class score would
        come back as ~0.81 or lower. Pinning the exact value catches that.
        """
        raw = make_raw_output([(320.0, 320.0, 10.0, 10.0)], [0], [0.9])
        _, scores, _ = decode_predictions(raw, confidence_threshold=0.25)
        assert scores[0] == pytest.approx(0.9, abs=1e-6)

    def test_rejects_malformed_output_shape(self) -> None:
        with pytest.raises(ValueError, match="expected 2D or 3D"):
            decode_predictions(np.zeros((1, 2, 3, 4), dtype=np.float32), 0.25)

    def test_rejects_too_few_columns(self) -> None:
        with pytest.raises(ValueError, match="columns"):
            decode_predictions(np.zeros((1, 4, 100), dtype=np.float32), 0.25)


class TestNonMaxSuppression:
    def test_suppresses_overlapping_same_class_boxes(self) -> None:
        boxes = np.array(
            [[100.0, 100.0, 200.0, 200.0], [105.0, 105.0, 205.0, 205.0]],
            dtype=np.float32,
        )
        keep = non_max_suppression(
            boxes, np.array([0.9, 0.8], np.float32), np.array([0, 0]), 0.45, 0.25
        )
        assert len(keep) == 1
        assert keep[0] == 0, "the higher-scoring box must survive"

    def test_keeps_overlapping_boxes_of_different_classes(self) -> None:
        """The reason NMS must be class-aware.

        A person standing in front of a car produces heavily overlapping boxes.
        Class-agnostic NMS would delete one of them.
        """
        boxes = np.array(
            [[100.0, 100.0, 200.0, 200.0], [102.0, 102.0, 202.0, 202.0]],
            dtype=np.float32,
        )
        keep = non_max_suppression(
            boxes, np.array([0.9, 0.85], np.float32), np.array([0, 2]), 0.45, 0.25
        )
        assert len(keep) == 2

    def test_keeps_distant_same_class_boxes(self) -> None:
        boxes = np.array(
            [[0.0, 0.0, 50.0, 50.0], [500.0, 500.0, 550.0, 550.0]], dtype=np.float32
        )
        keep = non_max_suppression(
            boxes, np.array([0.9, 0.8], np.float32), np.array([0, 0]), 0.45, 0.25
        )
        assert len(keep) == 2

    def test_handles_empty_input(self) -> None:
        keep = non_max_suppression(
            np.empty((0, 4), np.float32),
            np.empty((0,), np.float32),
            np.empty((0,), np.int64),
            0.45,
            0.25,
        )
        assert keep.size == 0

    def test_returns_flat_indices(self) -> None:
        """OpenCV has returned both (N,) and (N,1) across versions."""
        boxes = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
        keep = non_max_suppression(
            boxes, np.array([0.9], np.float32), np.array([0]), 0.45, 0.25
        )
        assert keep.ndim == 1


class TestScaleBoxes:
    def test_removes_padding_and_scale(self) -> None:
        transform = LetterboxTransform(
            ratio=0.5,
            pad_x=100.0,
            pad_y=0.0,
            original_width=1000,
            original_height=500,
        )
        boxes = np.array([[150.0, 50.0, 250.0, 150.0]], dtype=np.float32)
        np.testing.assert_allclose(
            scale_boxes(boxes, transform)[0], [100.0, 100.0, 300.0, 300.0]
        )

    def test_clips_to_image_bounds(self) -> None:
        """Objects touching a frame edge routinely produce out-of-bounds boxes."""
        transform = LetterboxTransform(
            ratio=1.0,
            pad_x=0.0,
            pad_y=0.0,
            original_width=640,
            original_height=480,
        )
        boxes = np.array([[-50.0, -30.0, 900.0, 700.0]], dtype=np.float32)
        result = scale_boxes(boxes, transform)[0]
        assert result[0] == 0.0
        assert result[1] == 0.0
        assert result[2] == 640.0
        assert result[3] == 480.0

    def test_handles_empty_input(self) -> None:
        transform = LetterboxTransform(1.0, 0.0, 0.0, 640, 480)
        assert scale_boxes(np.empty((0, 4), np.float32), transform).shape == (0, 4)

    def test_does_not_mutate_input(self) -> None:
        transform = LetterboxTransform(0.5, 10.0, 20.0, 1000, 500)
        boxes = np.array([[100.0, 100.0, 200.0, 200.0]], dtype=np.float32)
        original = boxes.copy()
        scale_boxes(boxes, transform)
        np.testing.assert_array_equal(boxes, original)

    @pytest.mark.parametrize(
        ("width", "height"), [(1920, 1080), (640, 480), (500, 1200), (333, 777)]
    )
    def test_round_trip_recovers_original_coordinates(
        self, width: int, height: int
    ) -> None:
        """letterbox() then scale_boxes() must be the identity, within rounding.

        This is the test that catches an inverted transform. A known box in
        original space is projected forward into letterboxed space by hand, then
        mapped back through scale_boxes; the result must match where it started.
        """
        image = np.zeros((height, width, 3), dtype=np.uint8)
        _, transform = letterbox(image, size=640)

        known = np.array(
            [[0.1 * width, 0.2 * height, 0.6 * width, 0.7 * height]], dtype=np.float32
        )

        projected = known.copy()
        projected *= transform.ratio
        projected[:, [0, 2]] += transform.pad_x
        projected[:, [1, 3]] += transform.pad_y

        recovered = scale_boxes(projected, transform)
        np.testing.assert_allclose(recovered, known, atol=1.0)


class TestPostprocessPipeline:
    def test_end_to_end_produces_named_detections(self) -> None:
        raw = make_raw_output([(320.0, 320.0, 100.0, 100.0)], [0], [0.95])
        transform = LetterboxTransform(1.0, 0.0, 0.0, 640, 640)
        detections = postprocess(raw, transform, ("person", "bicycle"), 0.25, 0.45)
        assert len(detections) == 1
        assert detections[0].class_name == "person"
        assert detections[0].confidence == pytest.approx(0.95)

    def test_results_are_sorted_by_descending_confidence(self) -> None:
        raw = make_raw_output(
            [
                (100.0, 100.0, 20.0, 20.0),
                (300.0, 300.0, 20.0, 20.0),
                (500.0, 500.0, 20.0, 20.0),
            ],
            [0, 1, 2],
            [0.5, 0.9, 0.7],
        )
        transform = LetterboxTransform(1.0, 0.0, 0.0, 640, 640)
        detections = postprocess(raw, transform, ("a", "b", "c"), 0.25, 0.45)
        confidences = [d.confidence for d in detections]
        assert confidences == sorted(confidences, reverse=True)

    def test_returns_empty_tuple_when_nothing_detected(self) -> None:
        raw = np.zeros((1, 4 + NUM_CLASSES, 100), dtype=np.float32)
        transform = LetterboxTransform(1.0, 0.0, 0.0, 640, 640)
        assert postprocess(raw, transform, ("person",), 0.25, 0.45) == ()

    def test_falls_back_to_a_placeholder_for_unknown_class_index(self) -> None:
        """A model with more classes than the supplied names must not crash."""
        raw = make_raw_output([(320.0, 320.0, 50.0, 50.0)], [40], [0.9])
        transform = LetterboxTransform(1.0, 0.0, 0.0, 640, 640)
        detections = postprocess(raw, transform, ("person", "bicycle"), 0.25, 0.45)
        assert detections[0].class_name == "class_40"

    def test_boxes_stay_within_image_bounds(self) -> None:
        raw = make_raw_output([(320.0, 320.0, 5000.0, 5000.0)], [0], [0.9])
        transform = LetterboxTransform(1.0, 0.0, 0.0, 640, 480)
        box = postprocess(raw, transform, ("person",), 0.25, 0.45)[0].bbox
        assert 0 <= box.x1 <= box.x2 <= 640
        assert 0 <= box.y1 <= box.y2 <= 480
