"""Inference orchestration: admission control, thread dispatch, timeouts.

This is the implementation of docs/adr/0002-bounded-concurrency.md and the most
load-bearing module in the backend. Three problems are solved here that a naive
`await detector.detect(...)` inside a route would get wrong:

1. **Blocking the event loop.** `session.run()` is synchronous and CPU-bound.
   Calling it inline in an async handler stalls every other request, including
   health checks -- the server looks entirely dead rather than merely busy.
   Solved by `run_in_executor`, which works precisely because ONNX Runtime
   releases the GIL during `run()`.

2. **Unbounded queueing.** Accepting everything converts overload into
   ever-growing latency and memory until the process dies, while clients that
   already gave up still hold slots. Solved by a semaphore with an acquire
   timeout: over capacity, we reject fast with 503 + Retry-After.

3. **Runaway inference.** A pathological input could occupy a worker
   indefinitely. Solved by an overall wall-clock timeout.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from app.core.config import Settings
from app.core.logging_config import get_logger
from app.ml.detector import Detector
from app.core.metrics import inference_rejected_total, observe_inference
from app.ml.types import Detection, InferenceResult
from app.utils.exceptions import CapacityError, InferenceTimeoutError

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class DetectionOutcome:
    """Detections plus the queueing cost the client actually experienced.

    `queue_wait_ms` is tracked separately from inference time because they have
    different remedies: high inference time means a smaller model, high queue
    wait means more capacity. A single blended latency number hides which.
    """

    detections: tuple[Detection, ...]
    model_name: str
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    queue_wait_ms: float

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms

    @classmethod
    def from_inference(
        cls, result: InferenceResult, model_name: str, queue_wait_ms: float
    ) -> DetectionOutcome:
        return cls(
            detections=result.detections,
            model_name=model_name,
            preprocess_ms=result.preprocess_ms,
            inference_ms=result.inference_ms,
            postprocess_ms=result.postprocess_ms,
            queue_wait_ms=queue_wait_ms,
        )


class DetectionService:
    """Runs inference under bounded concurrency.

    One instance per process, created during application lifespan startup.
    """

    def __init__(self, detector: Detector, settings: Settings) -> None:
        self._detector = detector
        self._settings = settings

        # max_workers >= semaphore permits, enforced by Settings.validate_runtime.
        # If the pool were the tighter bound, work would queue inside the executor
        # where the semaphore's timeout cannot see it.
        self._executor = ThreadPoolExecutor(
            max_workers=settings.inference_max_workers,
            thread_name_prefix="inference",
        )
        self._semaphore = asyncio.Semaphore(settings.inference_max_concurrent)

        # Observable state for /health and Prometheus (Phase 3).
        self._in_flight = 0
        self._rejected_total = 0
        self._completed_total = 0

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def rejected_total(self) -> int:
        return self._rejected_total

    @property
    def completed_total(self) -> int:
        return self._completed_total

    @property
    def capacity(self) -> int:
        return self._settings.inference_max_concurrent

    @property
    def model_name(self) -> str:
        """Name of the loaded model.

        Exposed so callers (notably the cache key) never reach into `_detector`
        directly; the detector stays swappable behind the Protocol.
        """
        return self._detector.name

    async def detect_encoded(
        self,
        raw_bytes: bytes,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        detector: Detector | None = None,
        max_detections: int = 100,
        class_agnostic: bool = False,
        allowed_classes: frozenset[str] | None = None,
    ) -> DetectionOutcome:
        """Decode and detect, both behind admission control and off the loop.

        Preferred entry point for request handling. Decoding a large JPEG costs
        tens of milliseconds of CPU, so doing it before the semaphore means the
        server pays full decode cost for requests it is about to reject -- and
        doing it on the event loop blocks every other request while it runs.

        `detector` overrides the default model for this call. Model SELECTION is
        the registry's job; this service only owns admission control, so the
        chosen detector is passed in rather than looked up here.

        Callers must have already run `validate_image_header`, which is cheap
        enough to sit in front of admission control and rejects malformed input
        without consuming a slot.
        """
        return await self._run_guarded(
            lambda: self._decode_and_detect(
                raw_bytes,
                confidence_threshold,
                iou_threshold,
                detector or self._detector,
                max_detections,
                class_agnostic,
                allowed_classes,
            ),
            model_name=(detector or self._detector).name,
        )

    def _decode_and_detect(
        self,
        raw_bytes: bytes,
        confidence_threshold: float | None,
        iou_threshold: float | None,
        detector: Detector,
        max_detections: int,
        class_agnostic: bool,
        allowed_classes: frozenset[str] | None,
    ) -> InferenceResult:
        """Executed inside the thread pool. Never call from the event loop."""
        # Imported here rather than at module scope to keep the service free of
        # a hard dependency on the HTTP-layer validators.
        from app.utils.validators import decode_pixels

        image_bgr = decode_pixels(raw_bytes)
        return detector.detect(
            image_bgr,
            self._resolve_confidence(confidence_threshold),
            self._resolve_iou(iou_threshold),
            max_detections=max_detections,
            class_agnostic=class_agnostic,
            allowed_classes=allowed_classes,
        )

    def _resolve_confidence(self, value: float | None) -> float:
        return value if value is not None else self._settings.default_confidence_threshold

    def _resolve_iou(self, value: float | None) -> float:
        return value if value is not None else self._settings.default_iou_threshold

    async def detect(
        self,
        image_bgr: np.ndarray,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> DetectionOutcome:
        """Detect objects in an already-decoded image.

        Kept for callers that already hold a decoded frame (the video worker in
        Phase 2, and tests). Request handling should use `detect_encoded`.

        Raises:
            CapacityError: no slot became free within the acquire timeout.
            InferenceTimeoutError: inference exceeded its wall-clock budget.
            InferenceError: the model itself failed.
        """
        return await self._run_guarded(
            lambda: self._detector.detect(
                image_bgr,
                self._resolve_confidence(confidence_threshold),
                self._resolve_iou(iou_threshold),
            )
        )

    async def _run_guarded(
        self, work: Callable[[], InferenceResult], model_name: str | None = None
    ) -> DetectionOutcome:
        """Run `work` in the thread pool under admission control and timeouts.

        Single implementation of the ADR-0002 contract, shared by every entry
        point so no caller can accidentally bypass the semaphore.
        """
        queue_start = time.perf_counter()
        try:
            await asyncio.wait_for(
                self._semaphore.acquire(),
                timeout=self._settings.inference_acquire_timeout_seconds,
            )
        # Since 3.11 asyncio.TimeoutError IS the builtin TimeoutError.
        except TimeoutError as exc:
            self._rejected_total += 1
            inference_rejected_total.labels(self._detector.name).inc()
            retry_after = max(1, int(self._settings.inference_acquire_timeout_seconds))
            logger.warning(
                "inference rejected: at capacity",
                in_flight=self._in_flight,
                capacity=self.capacity,
                waited_ms=round((time.perf_counter() - queue_start) * 1000, 1),
                rejected_total=self._rejected_total,
            )
            raise CapacityError(
                "Inference capacity exceeded. Retry shortly.",
                retry_after_seconds=retry_after,
                in_flight=self._in_flight,
                capacity=self.capacity,
            ) from exc

        queue_wait_ms = (time.perf_counter() - queue_start) * 1000.0
        self._in_flight += 1

        try:
            loop = asyncio.get_running_loop()
            result = await asyncio.wait_for(
                loop.run_in_executor(self._executor, work),
                timeout=self._settings.inference_timeout_seconds,
            )
        except TimeoutError as exc:
            logger.error(
                "inference timed out",
                timeout_seconds=self._settings.inference_timeout_seconds,
                model=self._detector.name,
            )
            raise InferenceTimeoutError(
                f"Inference exceeded {self._settings.inference_timeout_seconds}s",
                model=self._detector.name,
            ) from exc
        finally:
            # Both counters must unwind on every path, including cancellation,
            # or the service leaks capacity until it permanently returns 503.
            self._in_flight -= 1
            self._semaphore.release()

        self._completed_total += 1
        outcome = DetectionOutcome.from_inference(
            result, model_name or self._detector.name, queue_wait_ms
        )

        observe_inference(
            model=outcome.model_name,
            preprocess_s=outcome.preprocess_ms / 1000.0,
            inference_s=outcome.inference_ms / 1000.0,
            postprocess_s=outcome.postprocess_ms / 1000.0,
            queue_wait_s=outcome.queue_wait_ms / 1000.0,
            object_count=len(outcome.detections),
        )

        logger.info(
            "detection completed",
            model=outcome.model_name,
            objects=len(outcome.detections),
            preprocess_ms=round(outcome.preprocess_ms, 1),
            inference_ms=round(outcome.inference_ms, 1),
            postprocess_ms=round(outcome.postprocess_ms, 1),
            queue_wait_ms=round(outcome.queue_wait_ms, 1),
        )
        return outcome

    def shutdown(self) -> None:
        """Drain the pool. Called from lifespan shutdown."""
        logger.info(
            "shutting down inference executor",
            completed=self._completed_total,
            rejected=self._rejected_total,
        )
        self._executor.shutdown(wait=True, cancel_futures=False)
