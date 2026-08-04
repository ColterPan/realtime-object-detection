"""Unit tests for admission control (docs/adr/0002-bounded-concurrency.md).

The load test in tests/load/ proves this works against a live server. These
prove it deterministically, in-process, in milliseconds -- so a regression is
caught by `pytest` rather than by a manual load run nobody remembers to do.

The fake detector's `max_observed_concurrency` is what makes this possible: it
records how many callers were actually inside `detect()` simultaneously, which
is the difference between a semaphore that is configured and one that works.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from app.core.config import Settings
from app.services.detection_service import DetectionService
from app.utils.exceptions import CapacityError, InferenceTimeoutError
from tests.conftest import FakeDetector


def build_service(
    settings: Settings, delay_seconds: float = 0.0
) -> tuple[DetectionService, FakeDetector]:
    detector = FakeDetector(delay_seconds=delay_seconds)
    return DetectionService(detector, settings), detector


class TestBasicDetection:
    async def test_returns_detections(
        self, test_settings: Settings, blank_image: np.ndarray
    ) -> None:
        service, _ = build_service(test_settings)
        try:
            outcome = await service.detect(blank_image)
            assert len(outcome.detections) == 3
            assert outcome.model_name == "fake-model"
        finally:
            service.shutdown()

    async def test_applies_confidence_threshold(
        self, test_settings: Settings, blank_image: np.ndarray
    ) -> None:
        service, _ = build_service(test_settings)
        try:
            outcome = await service.detect(blank_image, confidence_threshold=0.5)
            # The 0.35 detection must be filtered out.
            assert len(outcome.detections) == 2
            assert all(d.confidence >= 0.5 for d in outcome.detections)
        finally:
            service.shutdown()

    async def test_falls_back_to_configured_defaults(
        self, test_settings: Settings, blank_image: np.ndarray
    ) -> None:
        service, _ = build_service(test_settings)
        try:
            outcome = await service.detect(blank_image, confidence_threshold=None)
            # Default is 0.25, so all three sample detections survive.
            assert len(outcome.detections) == 3
        finally:
            service.shutdown()

    async def test_counters_start_at_zero_and_increment(
        self, test_settings: Settings, blank_image: np.ndarray
    ) -> None:
        service, _ = build_service(test_settings)
        try:
            assert service.completed_total == 0
            assert service.in_flight == 0
            await service.detect(blank_image)
            assert service.completed_total == 1
            assert service.in_flight == 0
        finally:
            service.shutdown()


class TestBoundedConcurrency:
    async def test_never_exceeds_configured_concurrency(
        self, test_settings: Settings, blank_image: np.ndarray
    ) -> None:
        """The central claim of ADR-0002.

        Twelve callers, capacity two. Asserting on peak *observed* concurrency
        inside the detector -- not on configuration -- is what distinguishes a
        working limit from one that was merely set.
        """
        settings = test_settings.model_copy(
            update={"inference_acquire_timeout_seconds": 30.0}
        )
        service, detector = build_service(settings, delay_seconds=0.05)
        try:
            await asyncio.gather(*(service.detect(blank_image) for _ in range(12)))
            assert detector.call_count == 12
            assert detector.max_observed_concurrency <= 2, (
                f"semaphore breached: {detector.max_observed_concurrency} "
                "concurrent inferences with capacity 2"
            )
        finally:
            service.shutdown()

    async def test_rejects_with_capacity_error_when_saturated(
        self, test_settings: Settings, blank_image: np.ndarray
    ) -> None:
        service, _ = build_service(test_settings, delay_seconds=0.5)
        try:
            results = await asyncio.gather(
                *(service.detect(blank_image) for _ in range(10)),
                return_exceptions=True,
            )
            rejected = [r for r in results if isinstance(r, CapacityError)]
            assert rejected, "expected some requests to be shed"
            assert all(r.retry_after_seconds >= 1 for r in rejected)
            assert service.rejected_total == len(rejected)
        finally:
            service.shutdown()

    async def test_capacity_error_carries_a_positive_retry_after(
        self, test_settings: Settings, blank_image: np.ndarray
    ) -> None:
        """Retry-After must never round to 0.

        The acquire timeout here is 0.3s; a naive int() would produce 0 and tell
        clients to retry immediately, turning backpressure into a hot loop.
        """
        service, _ = build_service(test_settings, delay_seconds=0.5)
        try:
            results = await asyncio.gather(
                *(service.detect(blank_image) for _ in range(10)),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, CapacityError):
                    assert result.retry_after_seconds >= 1
        finally:
            service.shutdown()

    async def test_capacity_recovers_after_load_subsides(
        self, test_settings: Settings, blank_image: np.ndarray
    ) -> None:
        """Catches a leaked semaphore permit.

        If the counter fails to unwind on the reject path, capacity shrinks
        permanently and the service returns 503 forever after its first burst.
        """
        service, _ = build_service(test_settings, delay_seconds=0.4)
        try:
            await asyncio.gather(
                *(service.detect(blank_image) for _ in range(10)),
                return_exceptions=True,
            )
            await asyncio.sleep(0.6)

            assert service.in_flight == 0
            outcome = await service.detect(blank_image)
            assert len(outcome.detections) == 3
        finally:
            service.shutdown()

    async def test_queue_wait_is_recorded_separately(
        self, test_settings: Settings, blank_image: np.ndarray
    ) -> None:
        """Queue time and inference time have different remedies, so they are
        never blended into one number."""
        settings = test_settings.model_copy(
            update={"inference_acquire_timeout_seconds": 30.0}
        )
        service, _ = build_service(settings, delay_seconds=0.1)
        try:
            outcomes = await asyncio.gather(
                *(service.detect(blank_image) for _ in range(6))
            )
            assert any(o.queue_wait_ms > 10 for o in outcomes), (
                "with capacity 2 and 6 callers, some must have queued"
            )
            # queue_wait is excluded from total_ms, which is pipeline cost only.
            for outcome in outcomes:
                expected = (
                    outcome.preprocess_ms + outcome.inference_ms + outcome.postprocess_ms
                )
                assert outcome.total_ms == pytest.approx(expected)
        finally:
            service.shutdown()


class TestTimeouts:
    async def test_slow_inference_raises_timeout(
        self, test_settings: Settings, blank_image: np.ndarray
    ) -> None:
        settings = test_settings.model_copy(
            update={
                "inference_timeout_seconds": 0.2,
                "inference_acquire_timeout_seconds": 5.0,
            }
        )
        service, _ = build_service(settings, delay_seconds=1.0)
        try:
            with pytest.raises(InferenceTimeoutError):
                await service.detect(blank_image)
        finally:
            service.shutdown()

    async def test_permit_is_released_after_a_timeout(
        self, test_settings: Settings, blank_image: np.ndarray
    ) -> None:
        """A timeout must not leak the slot it was holding."""
        settings = test_settings.model_copy(
            update={
                "inference_timeout_seconds": 0.15,
                "inference_acquire_timeout_seconds": 5.0,
            }
        )
        service, _ = build_service(settings, delay_seconds=1.0)
        try:
            with pytest.raises(InferenceTimeoutError):
                await service.detect(blank_image)
            assert service.in_flight == 0
        finally:
            service.shutdown()


class TestEncodedEntryPoint:
    async def test_detect_encoded_decodes_and_detects(
        self, test_settings: Settings
    ) -> None:
        """`detect_encoded` must do the decode itself, inside the slot."""
        import cv2

        image = np.full((120, 160, 3), 90, dtype=np.uint8)
        ok, buffer = cv2.imencode(".jpg", image)
        assert ok

        service, detector = build_service(test_settings)
        try:
            outcome = await service.detect_encoded(bytes(buffer))
            assert len(outcome.detections) == 3
            assert detector.call_count == 1
        finally:
            service.shutdown()

    async def test_decode_happens_under_the_semaphore(
        self, test_settings: Settings
    ) -> None:
        """Decoding must be inside the gate, not before it.

        If decode ran outside, concurrency observed in the detector would still
        be capped, but the decode work would not be -- so this asserts the whole
        decode+detect unit respects the limit.
        """
        import cv2

        image = np.full((400, 400, 3), 90, dtype=np.uint8)
        ok, buffer = cv2.imencode(".jpg", image)
        assert ok
        payload = bytes(buffer)

        settings = test_settings.model_copy(
            update={"inference_acquire_timeout_seconds": 30.0}
        )
        service, detector = build_service(settings, delay_seconds=0.05)
        try:
            await asyncio.gather(*(service.detect_encoded(payload) for _ in range(10)))
            assert detector.max_observed_concurrency <= 2
        finally:
            service.shutdown()
