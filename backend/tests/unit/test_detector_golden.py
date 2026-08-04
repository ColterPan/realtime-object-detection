"""Golden-file regression test for the full detection pipeline.

Unit tests cover the transforms in isolation with synthetic tensors. This test
runs the real model over a real photograph and pins the result, which is the
only thing that catches a whole class of bugs where every stage is individually
correct but the composition is wrong.

The fixture (bus.jpg) is the standard Ultralytics reference image. Its expected
content -- one bus and four people -- is externally verifiable, so this asserts
against ground truth rather than against whatever the code happened to emit.

Skips rather than fails when the model is absent: a fresh clone has no weights
until `python scripts/export_model.py` runs.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.ml.detector import OnnxYoloDetector
from app.ml.types import BoundingBox

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = REPO_ROOT / "models" / "yolov8n.onnx"
GOLDEN_IMAGE = Path(__file__).resolve().parents[1] / "fixtures" / "golden" / "bus.jpg"

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.is_file() or not GOLDEN_IMAGE.is_file(),
    reason="model or golden fixture missing; run scripts/export_model.py",
)


def iou(a: BoundingBox, b: BoundingBox) -> float:
    """Intersection over union, used for tolerant box comparison."""
    inter_x1, inter_y1 = max(a.x1, b.x1), max(a.y1, b.y1)
    inter_x2, inter_y2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


@pytest.fixture(scope="module")
def detector() -> OnnxYoloDetector:
    return OnnxYoloDetector(MODEL_PATH, "yolov8n")


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    img = cv2.imread(str(GOLDEN_IMAGE))
    assert img is not None, f"could not decode {GOLDEN_IMAGE}"
    return img


class TestGoldenDetection:
    def test_detects_the_expected_objects(self, detector, image) -> None:
        """Ground truth: one bus, four people."""
        result = detector.detect(image, confidence_threshold=0.25, iou_threshold=0.45)
        names = [d.class_name for d in result.detections]
        assert names.count("bus") == 1
        assert names.count("person") == 4
        assert len(result.detections) == 5

    def test_class_aware_nms_keeps_overlapping_different_classes(
        self, detector, image
    ) -> None:
        """The regression this guards against.

        The bus box overlaps all three foreground person boxes substantially.
        Class-agnostic NMS would suppress the people and leave only the bus, so
        an assertion that the overlap is real AND both survive is what proves
        the class-offset trick is still in place.
        """
        result = detector.detect(image, confidence_threshold=0.25, iou_threshold=0.45)
        bus = next(d for d in result.detections if d.class_name == "bus")
        people = [d for d in result.detections if d.class_name == "person"]

        assert len(people) == 4
        overlapping = [p for p in people if iou(bus.bbox, p.bbox) > 0.05]
        assert len(overlapping) >= 3, (
            "expected the bus to overlap several people; if it does not, this "
            "test can no longer detect class-agnostic NMS regressions"
        )

    def test_confidences_are_not_scaled_by_a_phantom_objectness(
        self, detector, image
    ) -> None:
        """YOLOv8 has no objectness row.

        Reintroducing a v5-style objectness multiply would drag the top
        confidences from ~0.88 down toward ~0.7. The floor here is set high
        enough to catch that but low enough to tolerate runtime float drift.
        """
        result = detector.detect(image, confidence_threshold=0.25, iou_threshold=0.45)
        top_three = sorted((d.confidence for d in result.detections), reverse=True)[:3]
        assert all(c > 0.80 for c in top_three), f"suspiciously low: {top_three}"

    def test_boxes_are_in_original_image_coordinates(self, detector, image) -> None:
        """Not letterboxed 640x640 space -- the commonest transform bug."""
        height, width = image.shape[:2]
        result = detector.detect(image, confidence_threshold=0.25)

        for det in result.detections:
            box = det.bbox
            assert 0 <= box.x1 < box.x2 <= width
            assert 0 <= box.y1 < box.y2 <= height

        # The bus spans most of this frame; if boxes were left in 640-space its
        # width would cap at 640 rather than approaching the true 810.
        bus = next(d for d in result.detections if d.class_name == "bus")
        assert bus.bbox.width > 700

    def test_edge_touching_box_is_clipped_not_negative(self, detector, image) -> None:
        result = detector.detect(image, confidence_threshold=0.25)
        assert min(d.bbox.x1 for d in result.detections) >= 0.0

    def test_results_are_deterministic(self, detector, image) -> None:
        first = detector.detect(image, confidence_threshold=0.25)
        second = detector.detect(image, confidence_threshold=0.25)
        assert [d.to_dict() for d in first.detections] == [
            d.to_dict() for d in second.detections
        ]

    def test_higher_threshold_yields_fewer_detections(self, detector, image) -> None:
        low = detector.detect(image, confidence_threshold=0.25)
        high = detector.detect(image, confidence_threshold=0.85)
        assert len(high.detections) < len(low.detections)
        assert all(d.confidence >= 0.85 for d in high.detections)

    def test_timing_breakdown_is_populated(self, detector, image) -> None:
        result = detector.detect(image)
        assert result.preprocess_ms > 0
        assert result.inference_ms > 0
        assert result.total_ms == pytest.approx(
            result.preprocess_ms + result.inference_ms + result.postprocess_ms
        )


class TestDetectorContract:
    def test_exposes_eighty_coco_classes_from_model_metadata(self, detector) -> None:
        assert len(detector.class_names) == 80
        assert detector.class_names[0] == "person"
        assert detector.class_names[5] == "bus"

    def test_rejects_out_of_range_thresholds(self, detector, image) -> None:
        from app.utils.exceptions import InferenceError

        with pytest.raises(InferenceError, match="confidence_threshold"):
            detector.detect(image, confidence_threshold=1.5)
        with pytest.raises(InferenceError, match="iou_threshold"):
            detector.detect(image, iou_threshold=-0.1)

    def test_missing_model_raises_model_load_error(self) -> None:
        from app.utils.exceptions import ModelLoadError

        with pytest.raises(ModelLoadError, match="not found"):
            OnnxYoloDetector(REPO_ROOT / "models" / "does_not_exist.onnx", "ghost")
