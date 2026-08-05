"""Multi-model registry.

Accuracy on this project is bounded by two things, and it is worth being precise
about which is which:

1. **Model capacity.** yolov8n is the smallest YOLOv8 variant (~3.2M params).
   Larger variants are meaningfully better at small, occluded, and ambiguous
   objects, at a proportional cost in latency. Offering the choice lets a user
   trade one for the other per request.

2. **Vocabulary.** Every COCO model knows exactly 80 classes. An object outside
   that set -- a suspension trainer, a router, a houseplant pot -- cannot be
   detected correctly by ANY of them. Faced with a long fabric strap the model's
   nearest options are literally `tie` and `scissors`, and it will pick one with
   low confidence. No amount of model size or threshold tuning fixes this; only
   a different training set would.

Models are loaded lazily on first use, then cached for the process lifetime.
Eager-loading all three would cost ~1s of startup and ~250MB of RSS for variants
that may never be requested.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings
from app.core.logging_config import get_logger
from app.ml.detector import OnnxYoloDetector
from app.utils.exceptions import ModelLoadError, ValidationError

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Static description of a selectable model.

    `relative_speed` and `quality` are coarse guidance for the UI, derived from
    measured benchmarks -- not vendor claims. See scripts/benchmark.py.
    """

    name: str
    display_name: str
    description: str
    params_millions: float
    relative_speed: str
    quality: str


# Ordered fastest to most accurate. Only variants small enough to be usable on
# CPU are offered; yolov8l/x are 3-10x slower again and would blow the latency
# budget entirely on this hardware.
# Speed figures are MEASURED on the reference hardware by scripts/benchmark.py
# (i7-1165G7, 4 cores, 640px, 25 iterations), not estimated. An earlier version
# of this file guessed "2.5x" and "6x"; the real costs are 3.3x and 10x.
AVAILABLE_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="yolov8n",
        display_name="Nano",
        description="Fastest. The only variant suited to webcam and live use.",
        params_millions=3.2,
        relative_speed="56 ms · 17 FPS",
        quality="baseline",
    ),
    ModelSpec(
        name="yolov8s",
        display_name="Small",
        description="Holds detections at high thresholds that Nano loses.",
        params_millions=11.2,
        relative_speed="185 ms · 5.3 FPS",
        quality="better",
    ),
    ModelSpec(
        name="yolov8m",
        display_name="Medium",
        description="Most accurate offered. Exceeds the 500 ms budget — stills only.",
        params_millions=25.9,
        relative_speed="561 ms · 1.7 FPS",
        quality="best",
    ),
)

MODEL_SPECS: dict[str, ModelSpec] = {spec.name: spec for spec in AVAILABLE_MODELS}


class ModelRegistry:
    """Lazily loads and caches detectors by name.

    Thread-safe: FastAPI dispatches inference to a thread pool, so two requests
    for an unloaded model can arrive concurrently. Without the lock both would
    construct a session, doubling the memory cost and wasting a load.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._detectors: dict[str, OnnxYoloDetector] = {}
        self._lock = threading.Lock()

    @property
    def default_model(self) -> str:
        return self._settings.default_model

    def available(self) -> list[ModelSpec]:
        """Specs for models whose weights actually exist on disk.

        Filtered by presence rather than listing all three unconditionally: the
        UI must not offer a model that will 503 on selection.
        """
        return [spec for spec in AVAILABLE_MODELS if self._path_for(spec.name).is_file()]

    def is_loaded(self, name: str) -> bool:
        return name in self._detectors

    def loaded_names(self) -> list[str]:
        return sorted(self._detectors)

    def resolve(self, requested: str | None) -> str:
        """Validate a requested model name, falling back to the default.

        Validated against the allowlist rather than the filesystem, so a crafted
        name can never become a path.
        """
        if requested is None:
            return self.default_model
        if requested not in MODEL_SPECS:
            raise ValidationError(
                f"unknown model {requested!r}; available: {sorted(MODEL_SPECS)}",
                requested=requested,
            )
        return requested

    def get(self, name: str | None = None) -> OnnxYoloDetector:
        """Return a loaded detector, loading it on first request."""
        resolved = self.resolve(name)

        detector = self._detectors.get(resolved)
        if detector is not None:
            return detector

        with self._lock:
            # Re-check inside the lock: another thread may have loaded it while
            # this one waited.
            detector = self._detectors.get(resolved)
            if detector is not None:
                return detector

            path = self._path_for(resolved)
            if not path.is_file():
                raise ModelLoadError(
                    f"model {resolved!r} is not available on this server",
                    model=resolved,
                    hint=f"run: python scripts/export_model.py --models {resolved[-1]}",
                )

            logger.info("loading model on demand", model=resolved)
            detector = OnnxYoloDetector(
                model_path=path,
                name=resolved,
                input_size=self._settings.model_input_size,
                intra_op_threads=self._settings.ort_intra_op_threads,
                inter_op_threads=self._settings.ort_inter_op_threads,
            )
            self._detectors[resolved] = detector
            return detector

    def _path_for(self, name: str) -> Path:
        # `name` has already passed the allowlist check in resolve(); this is
        # the only place a model name touches the filesystem.
        return self._settings.model_dir / f"{name}.onnx"
