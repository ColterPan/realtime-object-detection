"""Tests for the accuracy and clutter controls added after real-world use.

These exist because of a concrete failure: a photo of gym equipment at
confidence 0.05 produced 13 overlapping boxes labelled tie/scissors/tie/tie on a
single strap. Two separate causes, and it is worth keeping them distinct:

  * The threshold was far too low. Below ~0.20 YOLO emits mostly noise.
  * A suspension trainer is not one of the 80 COCO classes, so no model can
    label it correctly. It gets matched to the nearest thing it knows.

Only the first is fixable in code. `class_agnostic` and `max_detections` make
the second *presentable* -- one best guess instead of five conflicting ones.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.ml.postprocessing import non_max_suppression, postprocess
from app.ml.registry import AVAILABLE_MODELS, MODEL_SPECS, ModelRegistry
from app.ml.types import LetterboxTransform
from app.utils.exceptions import ModelLoadError, ValidationError

NUM_CLASSES = 80
IDENTITY = LetterboxTransform(1.0, 0.0, 0.0, 640, 640)


def make_output(
    entries: list[tuple[tuple[float, float, float, float], int, float]],
    num_anchors: int = 100,
) -> np.ndarray:
    output = np.zeros((1, 4 + NUM_CLASSES, num_anchors), dtype=np.float32)
    for i, (box, class_id, score) in enumerate(entries):
        output[0, 0:4, i] = box
        output[0, 4 + class_id, i] = score
    return output


class TestClassAgnosticNms:
    def test_class_aware_keeps_overlapping_different_classes(self) -> None:
        """The default, and the reason it is the default."""
        boxes = np.array(
            [[100.0, 100.0, 200.0, 200.0], [102.0, 102.0, 202.0, 202.0]],
            dtype=np.float32,
        )
        keep = non_max_suppression(
            boxes,
            np.array([0.9, 0.85], np.float32),
            np.array([0, 2]),
            0.45,
            0.25,
            class_agnostic=False,
        )
        assert len(keep) == 2

    def test_class_agnostic_collapses_them_to_one(self) -> None:
        """The opposite failure: one object, several conflicting guesses.

        A strap that is not in COCO collects `tie` and `scissors` boxes at the
        same place. Agnostic NMS keeps only the highest-scoring label.
        """
        boxes = np.array(
            [[100.0, 100.0, 200.0, 200.0], [102.0, 102.0, 202.0, 202.0]],
            dtype=np.float32,
        )
        keep = non_max_suppression(
            boxes,
            np.array([0.9, 0.85], np.float32),
            np.array([0, 2]),
            0.45,
            0.25,
            class_agnostic=True,
        )
        assert len(keep) == 1
        assert keep[0] == 0, "the higher-scoring label must survive"

    def test_agnostic_still_keeps_distant_objects(self) -> None:
        """It suppresses by OVERLAP, not by class. Separate objects survive."""
        boxes = np.array(
            [[0.0, 0.0, 50.0, 50.0], [500.0, 500.0, 550.0, 550.0]], dtype=np.float32
        )
        keep = non_max_suppression(
            boxes,
            np.array([0.9, 0.8], np.float32),
            np.array([0, 2]),
            0.45,
            0.25,
            class_agnostic=True,
        )
        assert len(keep) == 2

    def test_reproduces_the_reported_clutter_case(self) -> None:
        """Five stacked guesses on one object -> one label."""
        entries = [
            ((150.0, 300.0, 40.0, 400.0), 27, 0.33),  # tie
            ((152.0, 302.0, 42.0, 402.0), 76, 0.21),  # scissors
            ((149.0, 298.0, 41.0, 398.0), 27, 0.20),  # tie
            ((151.0, 301.0, 40.0, 401.0), 27, 0.11),  # tie
            ((153.0, 303.0, 43.0, 403.0), 76, 0.11),  # scissors
        ]
        raw = make_output(entries)
        names = tuple(f"c{i}" for i in range(NUM_CLASSES))

        aware = postprocess(raw, IDENTITY, names, 0.10, 0.45, class_agnostic=False)
        agnostic = postprocess(raw, IDENTITY, names, 0.10, 0.45, class_agnostic=True)

        assert len(aware) > 1, "class-aware keeps one box per class, as designed"
        assert len(agnostic) == 1
        assert agnostic[0].confidence == pytest.approx(0.33)


class TestMaxDetections:
    def test_caps_the_number_returned(self) -> None:
        entries = [
            ((i * 40.0 + 20, 50.0, 20.0, 20.0), i % NUM_CLASSES, 0.9 - i * 0.01)
            for i in range(15)
        ]
        raw = make_output(entries)
        names = tuple(f"c{i}" for i in range(NUM_CLASSES))

        assert len(postprocess(raw, IDENTITY, names, 0.1, 0.45, max_detections=5)) == 5

    def test_keeps_the_most_confident_ones(self) -> None:
        """Capping must not be arbitrary -- the survivors are the top-N."""
        entries = [
            ((i * 40.0 + 20, 50.0, 20.0, 20.0), i, 0.20 + i * 0.05) for i in range(8)
        ]
        raw = make_output(entries)
        names = tuple(f"c{i}" for i in range(NUM_CLASSES))

        kept = postprocess(raw, IDENTITY, names, 0.1, 0.45, max_detections=3)
        assert len(kept) == 3
        assert [round(d.confidence, 2) for d in kept] == [0.55, 0.50, 0.45]

    def test_default_cap_does_not_truncate_normal_results(self) -> None:
        raw = make_output([((100.0, 100.0, 20.0, 20.0), 0, 0.9)])
        names = tuple(f"c{i}" for i in range(NUM_CLASSES))
        assert len(postprocess(raw, IDENTITY, names, 0.25, 0.45)) == 1


class TestClassFilter:
    def test_restricts_to_the_allowlist(self) -> None:
        entries = [
            ((100.0, 100.0, 20.0, 20.0), 0, 0.9),
            ((300.0, 100.0, 20.0, 20.0), 2, 0.8),
            ((500.0, 100.0, 20.0, 20.0), 5, 0.7),
        ]
        raw = make_output(entries)
        names = (
            "person",
            "bicycle",
            "car",
            "motorcycle",
            "airplane",
            "bus",
            *(f"c{i}" for i in range(6, NUM_CLASSES)),
        )

        kept = postprocess(
            raw,
            IDENTITY,
            names,
            0.25,
            0.45,
            allowed_classes=frozenset({"person", "bus"}),
        )
        assert {d.class_name for d in kept} == {"person", "bus"}

    def test_no_filter_returns_everything(self) -> None:
        raw = make_output(
            [((100.0, 100.0, 20.0, 20.0), 0, 0.9), ((300.0, 100.0, 20.0, 20.0), 2, 0.8)]
        )
        names = tuple(f"c{i}" for i in range(NUM_CLASSES))
        assert len(postprocess(raw, IDENTITY, names, 0.25, 0.45)) == 2

    def test_filter_matching_nothing_returns_empty(self) -> None:
        raw = make_output([((100.0, 100.0, 20.0, 20.0), 0, 0.9)])
        names = tuple(f"c{i}" for i in range(NUM_CLASSES))
        kept = postprocess(
            raw, IDENTITY, names, 0.25, 0.45, allowed_classes=frozenset({"giraffe"})
        )
        assert kept == ()


class TestModelRegistry:
    def test_specs_are_ordered_fastest_first(self) -> None:
        assert [s.name for s in AVAILABLE_MODELS] == ["yolov8n", "yolov8s", "yolov8m"]

    def test_every_spec_carries_measured_guidance(self) -> None:
        """A selector offering 'Medium' without saying it is 10x slower is not
        a real choice."""
        for spec in AVAILABLE_MODELS:
            assert spec.display_name
            assert spec.description
            assert spec.relative_speed
            assert spec.params_millions > 0

    def test_resolve_falls_back_to_the_default(self, test_settings) -> None:
        registry = ModelRegistry(test_settings)
        assert registry.resolve(None) == test_settings.default_model

    @pytest.mark.parametrize(
        "hostile",
        ["../../etc/passwd", "yolov8n/../../secret", "yolov8z", "", "yolov8n.onnx"],
    )
    def test_rejects_names_outside_the_allowlist(
        self, test_settings, hostile: str
    ) -> None:
        """The name becomes part of a filesystem path, so it is allowlisted
        rather than sanitised -- the whole traversal class is unreachable."""
        registry = ModelRegistry(test_settings)
        with pytest.raises(ValidationError, match="unknown model"):
            registry.resolve(hostile)

    def test_accepts_every_known_name(self, test_settings) -> None:
        registry = ModelRegistry(test_settings)
        for name in MODEL_SPECS:
            assert registry.resolve(name) == name

    def test_missing_weights_raise_a_clear_error(self, test_settings, tmp_path) -> None:
        registry = ModelRegistry(test_settings.model_copy(update={"model_dir": tmp_path}))
        with pytest.raises(ModelLoadError, match="not available"):
            registry.get("yolov8s")

    def test_available_reflects_what_is_on_disk(self, test_settings, tmp_path) -> None:
        empty = ModelRegistry(test_settings.model_copy(update={"model_dir": tmp_path}))
        assert empty.available() == []

        (tmp_path / "yolov8n.onnx").write_bytes(b"not a real model")
        one = ModelRegistry(test_settings.model_copy(update={"model_dir": tmp_path}))
        assert [s.name for s in one.available()] == ["yolov8n"]
