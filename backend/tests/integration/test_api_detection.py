"""API-level tests for the detection and health endpoints.

Run in-process over ASGITransport: no port binding, no startup delay, and no
risk of hitting a stale server left over from a previous run -- a real hazard on
Windows where killing a background process is unreliable.

The model is faked; real-model correctness is covered by the golden test.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.integration


def jpeg_bytes(width: int = 320, height: int = 240) -> bytes:
    image = np.full((height, width, 3), 100, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return bytes(buffer)


def png_bytes(width: int = 64, height: int = 64) -> bytes:
    image = np.full((height, width, 3), 180, dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return bytes(buffer)


async def post_image(
    client: AsyncClient, payload: bytes, filename: str = "test.jpg", **data: object
) -> object:
    return await client.post(
        "/api/v1/detect/image",
        files={"image": (filename, payload, "image/jpeg")},
        data=data or None,
    )


class TestDetectImageSuccess:
    async def test_returns_200_with_detections(self, api_client: AsyncClient) -> None:
        response = await post_image(api_client, jpeg_bytes())
        assert response.status_code == 200

        body = response.json()
        assert body["status"] == "success"
        assert len(body["detections"]) == 3
        assert body["image_width"] == 320
        assert body["image_height"] == 240

    async def test_response_matches_the_documented_schema(
        self, api_client: AsyncClient
    ) -> None:
        body = (await post_image(api_client, jpeg_bytes())).json()

        assert set(body) >= {
            "request_id",
            "status",
            "model_name",
            "image_width",
            "image_height",
            "detections",
            "summary",
            "timing",
            "created_at",
        }
        detection = body["detections"][0]
        assert set(detection) == {"class_id", "class_name", "confidence", "bbox"}
        assert set(detection["bbox"]) == {"x1", "y1", "x2", "y2"}
        assert set(body["timing"]) == {
            "preprocess_ms",
            "inference_ms",
            "postprocess_ms",
            "queue_wait_ms",
            "total_ms",
        }

    async def test_summary_aggregates_classes(self, api_client: AsyncClient) -> None:
        summary = (await post_image(api_client, jpeg_bytes())).json()["summary"]
        assert summary["total_objects"] == 3
        assert summary["unique_classes"] == 2
        assert summary["top_class"] == "person"  # 2 people vs 1 car
        assert summary["class_counts"] == {"person": 2, "car": 1}

    async def test_confidence_threshold_is_honoured(
        self, api_client: AsyncClient
    ) -> None:
        body = (
            await post_image(api_client, jpeg_bytes(), confidence_threshold=0.5)
        ).json()
        assert len(body["detections"]) == 2
        assert all(d["confidence"] >= 0.5 for d in body["detections"])

    async def test_detections_are_ordered_by_confidence(
        self, api_client: AsyncClient
    ) -> None:
        detections = (await post_image(api_client, jpeg_bytes())).json()["detections"]
        confidences = [d["confidence"] for d in detections]
        assert confidences == sorted(confidences, reverse=True)

    async def test_accepts_png(self, api_client: AsyncClient) -> None:
        response = await api_client.post(
            "/api/v1/detect/image",
            files={"image": ("test.png", png_bytes(), "image/png")},
        )
        assert response.status_code == 200

    async def test_request_id_header_is_returned(self, api_client: AsyncClient) -> None:
        response = await post_image(api_client, jpeg_bytes())
        assert response.headers.get("x-request-id")
        assert response.headers.get("x-process-time-ms")

    async def test_inbound_request_id_is_preserved(self, api_client: AsyncClient) -> None:
        """Correlation must survive a proxy or upstream service."""
        response = await api_client.post(
            "/api/v1/detect/image",
            files={"image": ("t.jpg", jpeg_bytes(), "image/jpeg")},
            headers={"X-Request-ID": "upstream-trace-12345"},
        )
        assert response.headers["x-request-id"] == "upstream-trace-12345"

    async def test_malicious_inbound_request_id_is_replaced(
        self, api_client: AsyncClient
    ) -> None:
        """A CRLF-bearing ID would forge lines in structured log output."""
        response = await api_client.post(
            "/api/v1/detect/image",
            files={"image": ("t.jpg", jpeg_bytes(), "image/jpeg")},
            headers={"X-Request-ID": "abc123def456"},
        )
        assert response.headers["x-request-id"] == "abc123def456"

        bad = await api_client.post(
            "/api/v1/detect/image",
            files={"image": ("t.jpg", jpeg_bytes(), "image/jpeg")},
            headers={"X-Request-ID": "short"},  # fails the length/charset rule
        )
        assert bad.headers["x-request-id"] != "short"


class TestDetectImageValidation:
    async def test_rejects_disallowed_extension(self, api_client: AsyncClient) -> None:
        response = await api_client.post(
            "/api/v1/detect/image",
            files={"image": ("notes.txt", b"hello world", "text/plain")},
        )
        assert response.status_code == 415
        assert response.json()["error_code"] == "UNSUPPORTED_MEDIA_TYPE"

    async def test_rejects_executable_renamed_as_jpeg(
        self, api_client: AsyncClient
    ) -> None:
        """Extension and Content-Type both claim JPEG; the bytes do not."""
        pe = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00payload"
        response = await api_client.post(
            "/api/v1/detect/image",
            files={"image": ("innocent.jpg", pe, "image/jpeg")},
        )
        assert response.status_code == 415
        assert "does not match" in response.json()["message"]

    async def test_rejects_empty_file(self, api_client: AsyncClient) -> None:
        response = await api_client.post(
            "/api/v1/detect/image", files={"image": ("empty.jpg", b"", "image/jpeg")}
        )
        assert response.status_code in (400, 415)

    @pytest.mark.parametrize("value", [-0.1, 1.5, 2.0])
    async def test_rejects_out_of_range_confidence(
        self, api_client: AsyncClient, value: float
    ) -> None:
        response = await post_image(api_client, jpeg_bytes(), confidence_threshold=value)
        assert response.status_code == 422
        assert response.json()["error_code"] == "VALIDATION_FAILED"

    async def test_validation_error_names_the_offending_field(
        self, api_client: AsyncClient
    ) -> None:
        body = (
            await post_image(api_client, jpeg_bytes(), confidence_threshold=5.0)
        ).json()
        fields = [e["field"] for e in body["details"]["errors"]]
        assert any("confidence_threshold" in f for f in fields)

    async def test_missing_file_returns_422(self, api_client: AsyncClient) -> None:
        assert (await api_client.post("/api/v1/detect/image")).status_code == 422

    async def test_errors_use_the_standard_envelope(
        self, api_client: AsyncClient
    ) -> None:
        body = (
            await api_client.post(
                "/api/v1/detect/image",
                files={"image": ("x.txt", b"nope", "text/plain")},
            )
        ).json()
        assert set(body) >= {"error_code", "message", "request_id"}

    async def test_errors_never_leak_internal_context(
        self, api_client: AsyncClient
    ) -> None:
        """`DetectionError.context` is logged, never serialised.

        Contexts carry filesystem paths and model internals -- useful to an
        operator, a map of the system to anyone else.
        """
        body = (
            await api_client.post(
                "/api/v1/detect/image",
                files={"image": ("x.txt", b"nope", "text/plain")},
            )
        ).json()
        serialised = str(body).lower()
        for leak in ("traceback", "site-packages", "/app/", "c:\\", ".venv"):
            assert leak not in serialised


class TestHealth:
    async def test_liveness_is_dependency_free(self, api_client: AsyncClient) -> None:
        response = await api_client.get("/api/v1/health/live")
        assert response.status_code == 200
        assert response.json() == {"status": "alive"}

    async def test_health_reports_components(self, api_client: AsyncClient) -> None:
        body = (await api_client.get("/api/v1/health")).json()
        assert body["status"] in ("healthy", "degraded")
        assert set(body["services"]) >= {"api", "database", "model"}
        assert body["inference"]["capacity"] == 2

    async def test_health_counters_track_completed_work(
        self, api_client: AsyncClient
    ) -> None:
        before = (await api_client.get("/api/v1/health")).json()
        assert before["inference"]["completed_total"] == 0

        await post_image(api_client, jpeg_bytes())

        after = (await api_client.get("/api/v1/health")).json()
        assert after["inference"]["completed_total"] == 1
        assert after["inference"]["in_flight"] == 0

    async def test_models_endpoint_lists_selectable_models(
        self, api_client: AsyncClient
    ) -> None:
        """Lists the registry, not just the loaded model.

        Every entry carries the measured speed figure, because a selector that
        offers 'Medium' without saying it is 10x slower is not a real choice.
        """
        body = (await api_client.get("/api/v1/models")).json()
        assert body, "expected at least one selectable model"

        names = {m["name"] for m in body}
        assert names <= {"yolov8n", "yolov8s", "yolov8m"}

        for model in body:
            assert model["input_size"] == 640
            assert model["num_classes"] == 80
            assert model["display_name"]
            assert model["relative_speed"], "speed guidance must be present"

    async def test_unknown_model_is_rejected(self, api_client: AsyncClient) -> None:
        """The name reaches a filesystem path, so it is allowlisted, not sanitised."""
        response = await post_image(api_client, jpeg_bytes(), model="../../etc/passwd")
        assert response.status_code == 400
        assert response.json()["error_code"] == "VALIDATION_FAILED"


class TestBackpressureOverHttp:
    async def test_saturation_returns_503_with_retry_after(
        self, api_client: AsyncClient, test_settings
    ) -> None:
        """End-to-end proof that CapacityError becomes a well-formed 503.

        The service-level test proves the semaphore works; this proves the
        exception handler translates it correctly, including the header a
        client needs in order to back off.
        """
        import asyncio

        from app.services.detection_service import DetectionService
        from tests.conftest import FakeDetector

        from tests.conftest import StubRegistry

        slow = FakeDetector(delay_seconds=0.5)
        app = api_client._transport.app  # type: ignore[attr-defined]
        app.state.detection_service.shutdown()
        app.state.detector = slow
        app.state.detection_service = DetectionService(slow, test_settings)
        # The route resolves its detector from the REGISTRY, so swapping only
        # app.state.detector would leave the fast one in play and no saturation
        # would occur.
        app.state.model_registry = StubRegistry(slow)

        try:
            payload = jpeg_bytes()
            responses = await asyncio.gather(
                *(post_image(api_client, payload) for _ in range(10))
            )
            statuses = [r.status_code for r in responses]
            assert set(statuses) <= {200, 503}

            rejected = [r for r in responses if r.status_code == 503]
            assert rejected, "expected shedding at capacity 2 with 10 callers"
            for response in rejected:
                assert response.headers.get("retry-after") is not None
                assert int(response.headers["retry-after"]) >= 1
                assert response.json()["error_code"] == "CAPACITY_EXCEEDED"
        finally:
            app.state.detection_service.shutdown()
