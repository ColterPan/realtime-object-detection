"""Integration tests against a RUNNING stack.

The history, statistics, and video endpoints are the parts that cannot be
meaningfully tested with stubs. Their behaviour IS the SQL — `percentile_cont`,
`date_trunc`, an EXISTS subquery that must not duplicate rows — and a fake
session would only assert that the code calls methods, not that the queries are
correct. Same for video: the point is that Celery actually picks the job up.

So these run against the real thing:

    docker compose up -d
    pytest tests/integration/test_live_stack.py

They SKIP rather than fail when the stack is down, so the default `pytest` run
stays fast and hermetic. That is a deliberate trade: it means a broken query can
reach a commit if nobody runs these, which is why CI runs the equivalent checks
in its `docker` job.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import httpx
import pytest

BASE_URL = "http://localhost:8000/api/v1"
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "golden" / "bus.jpg"

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def unique_jpeg(width: int = 320, height: int = 240) -> bytes:
    """A JPEG whose bytes differ on every call.

    Needed because the result cache is content-addressed: any fixed image is
    already cached by the time a test asking for a cache MISS runs again.
    """
    import secrets

    import numpy as np

    rng = np.random.default_rng(int.from_bytes(secrets.token_bytes(4), "little"))
    noise = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", noise)
    assert ok
    return bytes(buffer)


def stack_is_up() -> bool:
    try:
        return httpx.get(f"{BASE_URL}/health/live", timeout=2.0).status_code == 200
    except (httpx.HTTPError, OSError):
        return False


requires_stack = pytest.mark.skipif(
    not stack_is_up(),
    reason="live stack not running; start it with `docker compose up -d`",
)


@pytest.fixture(scope="module")
def client() -> httpx.Client:
    with httpx.Client(base_url=BASE_URL, timeout=60.0) as session:
        yield session


@pytest.fixture(scope="module")
def seeded(client: httpx.Client) -> str:
    """Ensure at least one persisted detection exists. Returns its id."""
    response = client.post(
        "/detect/image",
        files={"image": ("bus.jpg", FIXTURE.read_bytes(), "image/jpeg")},
        data={"confidence_threshold": "0.25"},
    )
    response.raise_for_status()
    return response.json()["request_id"]


def _find_by_request_id(
    client: httpx.Client, request_id: str, timeout_seconds: float = 10.0
) -> dict[str, object] | None:
    """Look a detection up by its request_id.

    Uses the exact-match filter rather than paging the whole listing. Paging was
    unavoidably racy: under concurrent writes the row could move off the page
    being searched, and the test failed roughly one run in four for reasons that
    had nothing to do with what it was testing.

    Still polls, because `get_session` commits during FastAPI's DEPENDENCY
    TEARDOWN -- after the response is sent -- so a client can hold a 200 for a
    moment before its row is visible on another connection. That is a real
    property of the API, documented rather than engineered away: moving the
    commit into the route would put transaction management back into handlers.
    """
    deadline = time.time() + timeout_seconds
    while True:
        body = client.get("/detections", params={"request_id": request_id}).json()
        if body["items"]:
            return body["items"][0]
        if time.time() >= deadline:
            return None
        time.sleep(0.1)


@requires_stack
class TestHistory:
    def test_lists_detections_newest_first(
        self, client: httpx.Client, seeded: str
    ) -> None:
        body = client.get("/detections", params={"page_size": 5}).json()
        assert body["total_count"] >= 1
        assert len(body["items"]) <= 5

        timestamps = [item["created_at"] for item in body["items"]]
        assert timestamps == sorted(timestamps, reverse=True)

    def test_page_size_is_capped_server_side(self, client: httpx.Client) -> None:
        """The cost of a huge page is ours, so the cap is not negotiable."""
        response = client.get("/detections", params={"page_size": 10_000})
        assert response.status_code == 422

    def test_pagination_does_not_repeat_rows(
        self, client: httpx.Client, seeded: str
    ) -> None:
        first = client.get("/detections", params={"page": 1, "page_size": 2}).json()
        if first["total_count"] < 4:
            pytest.skip("not enough rows to page through")
        second = client.get("/detections", params={"page": 2, "page_size": 2}).json()

        ids_a = {item["id"] for item in first["items"]}
        ids_b = {item["id"] for item in second["items"]}
        assert not (ids_a & ids_b), "pages must not overlap"

    def test_class_filter_does_not_duplicate_rows(self, client: httpx.Client) -> None:
        """The EXISTS subquery matters here.

        The reference image contains FOUR people. A plain JOIN on
        detected_objects would return that detection four times.
        """
        body = client.get(
            "/detections", params={"class_name": "person", "page_size": 50}
        ).json()
        ids = [item["id"] for item in body["items"]]
        assert len(ids) == len(set(ids)), "a JOIN leak would duplicate detections"

    def test_rejects_an_inverted_date_window(self, client: httpx.Client) -> None:
        response = client.get(
            "/detections",
            params={
                "start_date": "2030-01-01T00:00:00Z",
                "end_date": "2020-01-01T00:00:00Z",
            },
        )
        assert response.status_code == 400
        assert response.json()["error_code"] == "VALIDATION_FAILED"

    def test_fetches_one_detection_in_full(
        self, client: httpx.Client, seeded: str
    ) -> None:
        listed = client.get("/detections", params={"page_size": 1}).json()["items"][0]
        body = client.get(f"/detections/{listed['id']}").json()

        # The JSONB column replaying the original response is the point of
        # storing it alongside the normalised rows.
        assert "detections" in body
        assert "summary" in body
        assert body["id"] == listed["id"]

    def test_unknown_detection_id_is_404(self, client: httpx.Client) -> None:
        response = client.get("/detections/00000000-0000-0000-0000-000000000000")
        assert response.status_code == 404
        assert response.json()["error_code"] == "NOT_FOUND"

    def test_delete_removes_the_detection(self, client: httpx.Client) -> None:
        """Locates its OWN row by request_id.

        An earlier version took whatever was newest, which raced with any other
        test creating a detection and failed only when the suite ran in full.
        """
        response = client.post(
            "/detect/image",
            files={"image": ("bus.jpg", unique_jpeg(), "image/jpeg")},
        )
        # The suite makes enough requests to brush the 100/min rate limit. A
        # 429 here is the limiter working, not a defect -- but the row would
        # never exist, so the test must skip rather than report a false failure.
        if response.status_code in (429, 503):
            pytest.skip(f"shed by rate limiting or backpressure ({response.status_code})")
        assert response.status_code == 200, response.text
        request_id = response.json()["request_id"]

        body = response.json()
        # Cache hits persist too, so this assertion no longer guards
        # persistence -- it guards the FIXTURE. A "unique" image coming back
        # cached means unique_jpeg() is not producing unique bytes, and every
        # cache test downstream would be silently meaningless.
        assert body["cached"] is False, "unique image was unexpectedly cached"

        mine = _find_by_request_id(client, request_id)
        assert mine is not None, (
            f"detection {request_id} was not persisted "
            f"(cached={body['cached']}, objects={body['summary']['total_objects']})"
        )

        assert client.delete(f"/detections/{mine['id']}").status_code == 204
        assert client.get(f"/detections/{mine['id']}").status_code == 404


@requires_stack
class TestStatistics:
    def test_aggregates_are_internally_consistent(
        self, client: httpx.Client, seeded: str
    ) -> None:
        body = client.get("/statistics").json()

        assert body["total_detections"] >= 1
        assert body["total_objects"] >= body["total_detections"]
        assert 0.0 <= body["success_rate"] <= 1.0
        # percentile_cont must be >= the mean for a right-skewed latency
        # distribution; if p95 came back below the average, the window function
        # is wrong.
        assert body["p95_latency_ms"] >= body["avg_latency_ms"]

    def test_class_percentages_sum_to_about_100(self, client: httpx.Client) -> None:
        body = client.get("/statistics").json()
        if not body["top_classes"]:
            pytest.skip("no objects in the window")
        total = sum(c["percentage"] for c in body["top_classes"])
        # Only the top N are returned, so it can be under 100 but never over.
        assert total <= 100.5

    def test_percentages_share_one_denominator(self, client: httpx.Client) -> None:
        """Every percentage must be a share of the SAME total.

        The bound in the test above was too loose to catch the real bug: the
        denominator used to be the sum of the returned slice, so the column
        always summed to exactly 100 and `<= 100.5` passed no matter what. That
        overstated every class whenever more than TOP_CLASSES_LIMIT were present.

        Recovering the denominator directly from each row does not work --
        `percentage` is rounded to 2dp, so a class with 4 objects implies a
        total anywhere in a ~1.7% band. The largest count carries the smallest
        relative rounding error, so it anchors the denominator and every other
        row is checked against it to the precision actually published.
        """
        body = client.get("/statistics").json()
        rows = [c for c in body["top_classes"] if c["percentage"] > 0]
        if len(rows) < 2:
            pytest.skip("need at least two classes to compare denominators")

        anchor = max(rows, key=lambda c: c["count"])
        denominator = anchor["count"] / anchor["percentage"] * 100

        for row in rows:
            expected = row["count"] / denominator * 100
            assert abs(row["percentage"] - expected) <= 0.05, (
                f"{row['class_name']} is a share of a different total: "
                f"published {row['percentage']}, implied {expected:.2f}"
            )

        assert denominator >= sum(c["count"] for c in rows) - 1, (
            "the denominator is smaller than the objects already listed"
        )

    @pytest.mark.parametrize("group_by", ["hour", "day", "week"])
    def test_every_grouping_works(self, client: httpx.Client, group_by: str) -> None:
        response = client.get("/statistics", params={"group_by": group_by})
        assert response.status_code == 200
        assert isinstance(response.json()["time_series"], list)

    def test_rejects_an_unsupported_grouping(self, client: httpx.Client) -> None:
        assert (
            client.get("/statistics", params={"group_by": "fortnight"}).status_code == 422
        )

    def test_rejects_an_absurdly_wide_window(self, client: httpx.Client) -> None:
        response = client.get(
            "/statistics",
            params={
                "start_date": "1990-01-01T00:00:00Z",
                "end_date": "2030-01-01T00:00:00Z",
            },
        )
        assert response.status_code == 400


@requires_stack
class TestVideoPipeline:
    @pytest.fixture(scope="class")
    def clip(self, tmp_path_factory: pytest.TempPathFactory) -> bytes:
        """A short clip of the reference image, so detections are predictable."""
        path = tmp_path_factory.mktemp("video") / "clip.mp4"
        image = cv2.resize(cv2.imread(str(FIXTURE)), (405, 540))
        height, width = image.shape[:2]
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (width, height)
        )
        for _ in range(30):
            writer.write(image)
        writer.release()
        return path.read_bytes()

    def test_rejects_an_image_masquerading_as_video(self, client: httpx.Client) -> None:
        """Magic bytes are checked on the FIRST chunk, before writing the body."""
        response = client.post(
            "/detect/video",
            files={"video": ("clip.mp4", FIXTURE.read_bytes(), "video/mp4")},
        )
        assert response.status_code == 415

    def test_processes_a_video_end_to_end(
        self, client: httpx.Client, clip: bytes
    ) -> None:
        submitted = client.post(
            "/detect/video",
            files={"video": ("clip.mp4", clip, "video/mp4")},
            data={"skip_frames": "10"},
        )
        assert submitted.status_code == 202
        task_id = submitted.json()["task_id"]

        deadline = time.time() + 120
        state = None
        while time.time() < deadline:
            progress = client.get(f"/detect/video/{task_id}/progress").json()
            state = progress["state"]
            if progress["ready"]:
                break
            time.sleep(2)
        else:
            pytest.fail(f"video did not finish in 120s (last state: {state})")

        progress = client.get(f"/detect/video/{task_id}/progress").json()
        assert progress["failed"] is False
        # Guards the bug where Celery replaces PROGRESS meta with the result
        # payload and frames_total silently became 0 at 100%.
        assert progress["percent"] == 100.0
        assert progress["frames_total"] == progress["frames_processed"] > 0

        result = client.get(f"/detect/video/{task_id}/result").json()
        assert result["frames_processed"] == 3  # 30 frames, every 10th
        assert result["video"]["frame_count"] == 30

        # Every frame is the reference image: 4 people and 1 bus.
        timeline = result["object_timeline"]
        assert "person" in timeline
        assert timeline["person"]["frames_present"] == 3

    def test_result_before_completion_is_not_a_404(self, client: httpx.Client) -> None:
        """A 404 would tell a polling client to give up on a live task."""
        unknown = "11111111-2222-3333-4444-555555555555"
        response = client.get(f"/detect/video/{unknown}/result")
        assert response.status_code == 400
        assert "not ready" in response.json()["message"].lower()

    def test_malformed_task_id_is_rejected(self, client: httpx.Client) -> None:
        response = client.get("/detect/video/not-a-uuid/progress")
        assert response.status_code == 400


@requires_stack
class TestModelSelection:
    def test_every_advertised_model_actually_works(self, client: httpx.Client) -> None:
        """The registry filters by file presence, so anything listed must run."""
        models = client.get("/models").json()
        assert models

        for model in models:
            response = client.post(
                "/detect/image",
                files={"image": ("bus.jpg", FIXTURE.read_bytes(), "image/jpeg")},
                data={"model": model["name"], "confidence_threshold": "0.25"},
            )
            assert response.status_code == 200, f"{model['name']} failed"
            assert response.json()["model_name"] == model["name"]

    def test_all_models_agree_at_the_default_threshold(
        self, client: httpx.Client
    ) -> None:
        """Measured behaviour worth pinning: at 0.25 nano, small and medium all
        find exactly 4 people and 1 bus. They diverge at 0.50, where nano loses
        a person -- which is the actual argument for offering larger variants."""
        counts = {}
        for model in client.get("/models").json():
            body = client.post(
                "/detect/image",
                files={"image": ("bus.jpg", FIXTURE.read_bytes(), "image/jpeg")},
                data={"model": model["name"], "confidence_threshold": "0.25"},
            ).json()
            counts[model["name"]] = body["summary"]["class_counts"]

        for name, classes in counts.items():
            assert classes.get("person") == 4, f"{name} found {classes}"
            assert classes.get("bus") == 1, f"{name} found {classes}"

    def test_class_agnostic_reduces_clutter(self, client: httpx.Client) -> None:
        """At a low threshold the reference image picks up spurious extra
        labels; agnostic NMS must not INCREASE the count."""
        payload = {"image": ("bus.jpg", FIXTURE.read_bytes(), "image/jpeg")}
        aware = client.post(
            "/detect/image", files=payload, data={"confidence_threshold": "0.10"}
        ).json()
        agnostic = client.post(
            "/detect/image",
            files=payload,
            data={"confidence_threshold": "0.10", "class_agnostic": "true"},
        ).json()

        assert agnostic["summary"]["total_objects"] <= aware["summary"]["total_objects"]

    def test_max_detections_caps_output(self, client: httpx.Client) -> None:
        body = client.post(
            "/detect/image",
            files={"image": ("bus.jpg", FIXTURE.read_bytes(), "image/jpeg")},
            data={"confidence_threshold": "0.05", "max_detections": "2"},
        ).json()
        assert len(body["detections"]) <= 2

    def test_cache_serves_a_repeat_upload(self, client: httpx.Client) -> None:
        """Uses a freshly generated image so the content hash is unique.

        Relying on an "unusual" threshold to guarantee a miss was wrong: the key
        is content-addressed, so a previous run of this very test had already
        populated it and the first request came back cached.
        """
        image = unique_jpeg()
        payload = {"image": ("unique.jpg", image, "image/jpeg")}
        data = {"confidence_threshold": "0.31"}

        first_response = client.post("/detect/image", files=payload, data=data)
        if first_response.status_code in (429, 503):
            pytest.skip("shed by rate limiting or backpressure")
        assert first_response.status_code == 200, first_response.text

        first = first_response.json()
        second = client.post("/detect/image", files=payload, data=data).json()

        assert first["cached"] is False, "a brand-new image cannot be cached"
        assert second["cached"] is True
        # Same content, same parameters, so the same detections.
        assert second["summary"] == first["summary"]

    def test_rate_limit_headers_are_present(self, client: httpx.Client) -> None:
        response = client.post(
            "/detect/image",
            files={"image": ("bus.jpg", FIXTURE.read_bytes(), "image/jpeg")},
        )
        assert response.headers.get("x-ratelimit-limit")
        assert response.headers.get("x-ratelimit-remaining")


@requires_stack
class TestMetricsEndpoint:
    def test_exposes_prometheus_text_format(self, client: httpx.Client) -> None:
        response = httpx.get("http://localhost:8000/metrics", timeout=10.0)
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]

        for metric in (
            "http_requests_total",
            "inference_duration_seconds",
            "inference_in_flight",
            "inference_capacity",
        ):
            assert metric in response.text, f"{metric} missing"

    def test_does_not_leak_high_cardinality_labels(self, client: httpx.Client) -> None:
        """No UUID should ever appear in a metric label."""
        import re

        body = httpx.get("http://localhost:8000/metrics", timeout=10.0).text
        uuid_pattern = re.compile(
            r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
        )
        assert not uuid_pattern.search(body), "a raw id reached a metric label"
