"""Immutable value types for the inference pipeline.

Everything here is frozen. Detections flow from postprocessing through the
service layer to the API and the database; making them immutable means no layer
can quietly rewrite a coordinate downstream of where it was computed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned box in **original image** pixel coordinates (not letterboxed)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def to_dict(self) -> dict[str, float]:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}


@dataclass(frozen=True, slots=True)
class Detection:
    """A single detected object."""

    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox

    def to_dict(self) -> dict[str, object]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    """Records how an image was letterboxed, so boxes can be mapped back.

    `ratio` is the uniform scale applied before padding; `pad_x`/`pad_y` are the
    padding added to *each* side (i.e. half the total padding).
    """

    ratio: float
    pad_x: float
    pad_y: float
    original_width: int
    original_height: int


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """Detections plus the timing breakdown used for metrics and benchmarking."""

    detections: tuple[Detection, ...]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms
