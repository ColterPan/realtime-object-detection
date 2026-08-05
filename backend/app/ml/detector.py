"""ONNX Runtime detector.

The `Detector` Protocol is the seam that keeps the AGPL-licensed YOLOv8 weights
swappable: replacing them with an Apache-2.0 model (RT-DETR, YOLOX) means
writing one new class, not touching the service layer. See
docs/adr/0001-onnx-runtime-cpu.md.

Thread safety: `InferenceSession.run()` is thread-safe and releases the GIL, so
a single shared session driven by a small thread pool gives real parallelism.
One session is deliberately shared rather than one-per-request -- sessions are
expensive to construct and each holds its own memory arena.
"""

from __future__ import annotations

import ast
import logging
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import onnxruntime as ort

from app.ml.constants import COCO_CLASSES, DEFAULT_INPUT_SIZE
from app.ml.postprocessing import postprocess
from app.ml.preprocessing import preprocess
from app.ml.types import InferenceResult
from app.utils.exceptions import InferenceError, ModelLoadError

logger = logging.getLogger(__name__)


@runtime_checkable
class Detector(Protocol):
    """Anything that turns a BGR image into detections."""

    @property
    def name(self) -> str: ...

    @property
    def class_names(self) -> tuple[str, ...]: ...

    def detect(
        self,
        image_bgr: np.ndarray,
        confidence_threshold: float,
        iou_threshold: float,
        max_detections: int = 100,
        class_agnostic: bool = False,
        allowed_classes: frozenset[str] | None = None,
    ) -> InferenceResult: ...


def load_class_names(session: ort.InferenceSession) -> tuple[str, ...]:
    """Read class names from the ONNX metadata, falling back to COCO.

    Ultralytics stores names as a stringified Python dict ("{0: 'person', ...}")
    in `custom_metadata_map`. `ast.literal_eval` parses that safely -- unlike
    `eval`, it cannot execute code, which matters because model files are
    untrusted input in any pipeline that downloads weights.
    """
    try:
        metadata = session.get_modelmeta().custom_metadata_map
        raw_names = metadata.get("names")
        if not raw_names:
            logger.info("model metadata has no 'names'; using COCO defaults")
            return COCO_CLASSES

        parsed = ast.literal_eval(raw_names)
        if not isinstance(parsed, dict) or not parsed:
            logger.warning("model 'names' metadata is not a non-empty dict; using COCO")
            return COCO_CLASSES

        return tuple(str(parsed[key]) for key in sorted(parsed))
    except (ValueError, SyntaxError, KeyError, TypeError) as exc:
        # Malformed metadata is recoverable: COCO ordering is the sane default.
        logger.warning("could not parse class names from model metadata: %s", exc)
        return COCO_CLASSES


def build_session_options(
    intra_op_threads: int, inter_op_threads: int
) -> ort.SessionOptions:
    """Thread configuration for CPU inference.

    intra_op = physical cores: one inference uses every core.
    inter_op = 1: graph-level parallelism adds contention without helping a
    single sequential detection graph.

    Because one inference already saturates the CPU, request-level concurrency
    is capped separately by a semaphore rather than by growing these numbers.
    """
    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_op_threads
    options.inter_op_num_threads = inter_op_threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return options


class OnnxYoloDetector:
    """YOLOv8-family detector backed by ONNX Runtime on CPU."""

    def __init__(
        self,
        model_path: Path,
        name: str,
        input_size: int = DEFAULT_INPUT_SIZE,
        intra_op_threads: int = 4,
        inter_op_threads: int = 1,
    ) -> None:
        if not model_path.is_file():
            raise ModelLoadError(
                f"model file not found: {model_path.name}",
                path=str(model_path),
                hint="run: python scripts/export_model.py",
            )

        self._name = name
        self._input_size = input_size
        started = time.perf_counter()

        try:
            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=build_session_options(intra_op_threads, inter_op_threads),
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise ModelLoadError(
                f"failed to initialise ONNX session for {name}", path=str(model_path)
            ) from exc

        self._input_name = self._session.get_inputs()[0].name
        self._class_names = load_class_names(self._session)
        self.load_time_ms = (time.perf_counter() - started) * 1000.0

        logger.info(
            "loaded %s (%d classes, input %dpx) in %.0fms",
            name,
            len(self._class_names),
            input_size,
            self.load_time_ms,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def class_names(self) -> tuple[str, ...]:
        return self._class_names

    @property
    def input_size(self) -> int:
        return self._input_size

    def detect(
        self,
        image_bgr: np.ndarray,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
        class_agnostic: bool = False,
        allowed_classes: frozenset[str] | None = None,
    ) -> InferenceResult:
        """Run the full pipeline on one image.

        Blocking and CPU-bound: callers on the event loop must dispatch this to
        a thread pool (see app/services/detection_service.py).
        """
        if not 0.0 <= confidence_threshold <= 1.0:
            raise InferenceError(
                "confidence_threshold must be between 0 and 1",
                value=confidence_threshold,
            )
        if not 0.0 <= iou_threshold <= 1.0:
            raise InferenceError(
                "iou_threshold must be between 0 and 1", value=iou_threshold
            )

        t0 = time.perf_counter()
        tensor, transform = preprocess(image_bgr, size=self._input_size)
        t1 = time.perf_counter()

        try:
            outputs = self._session.run(None, {self._input_name: tensor})
        except Exception as exc:
            raise InferenceError(
                f"inference failed for model {self._name}",
                model=self._name,
                input_shape=tuple(tensor.shape),
            ) from exc
        t2 = time.perf_counter()

        detections = postprocess(
            raw_output=outputs[0],
            transform=transform,
            class_names=self._class_names,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            class_agnostic=class_agnostic,
            allowed_classes=allowed_classes,
        )
        t3 = time.perf_counter()

        return InferenceResult(
            detections=detections,
            preprocess_ms=(t1 - t0) * 1000.0,
            inference_ms=(t2 - t1) * 1000.0,
            postprocess_ms=(t3 - t2) * 1000.0,
        )
