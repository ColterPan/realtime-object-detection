"""Cache-hit and cold-path must agree on the observable contract.

This file exists because of a specific bug, and the bug is worth writing down
because the *category* will recur.

`POST /detect/image` has two paths that both return 200: cold (run inference)
and warm (serve from the content-addressed cache). Persistence was added to the
cold path only. The cache-hit branch returned early, on the stated theory that
"the original request already stored the row."

That premise is false whenever the original ran with `persist=false`:

    POST /detect/image?persist=false  -> 200, no row, but the CACHE IS WARMED
    POST /detect/image?persist=true   -> 200 from cache, still no row

The caller asked to persist, was told it succeeded, and received a `request_id`
that resolves to nothing through `GET /detections?request_id=`.

The reason it survived review is the reason it is tested here: the `api_client`
fixture sets no `app.state.cache`, so `getattr(..., "cache", None)` returned
None and the entire warm branch was unreachable in the fast suite. An untested
second path is where this class of bug always lives.
"""

from __future__ import annotations

import io

import pytest
from httpx import AsyncClient
from PIL import Image

from app.models import database as db
from tests.conftest import FakeCache

pytestmark = pytest.mark.asyncio


def jpeg_bytes(seed: int = 0) -> bytes:
    """A JPEG whose bytes depend on `seed`, so each test gets a fresh cache key."""
    image = Image.new("RGB", (320, 240), color=(seed % 256, 128, 200))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


async def post(
    client: AsyncClient, payload: bytes, *, persist: bool = True
) -> tuple[int, dict]:
    response = await client.post(
        f"/api/v1/detect/image?persist={str(persist).lower()}",
        files={"image": ("frame.jpg", payload, "image/jpeg")},
    )
    return response.status_code, response.json()


def rows(persisted: list[object]) -> list[db.Detection]:
    return [r for r in persisted if isinstance(r, db.Detection)]


class TestCacheHitStillPersists:
    async def test_warm_read_after_a_non_persisted_write(
        self, cached_api_client: tuple[AsyncClient, FakeCache, list[object]]
    ) -> None:
        """The exact regression. This failed before the fix."""
        client, cache, persisted = cached_api_client
        image = jpeg_bytes(seed=1)

        # Warms the cache, deliberately writes nothing.
        status, first = await post(client, image, persist=False)
        assert status == 200
        assert first["cached"] is False
        assert rows(persisted) == [], "persist=false must not write"
        assert len(cache.store) == 1, "...but it must still populate the cache"

        # Same bytes, now asking for a row. Served warm.
        status, second = await post(client, image, persist=True)
        assert status == 200
        assert second["cached"] is True, "second identical upload should hit cache"

        written = rows(persisted)
        assert len(written) == 1, (
            "a cache hit with persist=true wrote no history row; the request_id "
            "returned to the client resolves to nothing"
        )
        assert str(written[0].request_id) == second["request_id"], (
            "the persisted row must carry the request_id the client was given, "
            "otherwise ?request_id= lookup cannot find it"
        )

    async def test_cache_hit_respects_persist_false(
        self, cached_api_client: tuple[AsyncClient, FakeCache, list[object]]
    ) -> None:
        """The inverse must hold too, or the fix has overshot."""
        client, _, persisted = cached_api_client
        image = jpeg_bytes(seed=2)

        await post(client, image, persist=True)
        assert len(rows(persisted)) == 1

        status, second = await post(client, image, persist=False)
        assert status == 200
        assert second["cached"] is True
        assert len(rows(persisted)) == 1, "persist=false must not write, warm or cold"

    async def test_warm_and_cold_rows_are_equivalent(
        self, cached_api_client: tuple[AsyncClient, FakeCache, list[object]]
    ) -> None:
        """Both paths persist through `_persist`, so the rows must match.

        Everything except identity and timestamp is derived from the response,
        so any field one path stores and the other does not is a defect.
        """
        client, _, persisted = cached_api_client
        image = jpeg_bytes(seed=3)

        await post(client, image, persist=True)  # cold
        await post(client, image, persist=True)  # warm

        cold, warm = rows(persisted)
        for field in (
            "source_type",
            "content_hash",
            "model_name",
            "confidence_threshold",
            "iou_threshold",
            "objects_detected",
            "image_width",
            "image_height",
            "detection_data",
            "status",
        ):
            assert getattr(cold, field) == getattr(warm, field), (
                f"{field} differs between the cold and cached paths"
            )

        assert cold.request_id != warm.request_id, "each request needs its own id"

    async def test_normalised_objects_are_written_on_a_cache_hit(
        self, cached_api_client: tuple[AsyncClient, FakeCache, list[object]]
    ) -> None:
        """The child rows matter: /statistics reads DetectedObject, not JSONB.

        A cache hit that stored the parent without its objects would leave
        class breakdowns silently undercounting.
        """
        client, _, persisted = cached_api_client
        image = jpeg_bytes(seed=4)

        await post(client, image, persist=True)
        _, warm = await post(client, image, persist=True)

        cold_row, warm_row = rows(persisted)
        assert len(warm_row.objects) == len(cold_row.objects)
        assert len(warm_row.objects) == len(warm["detections"])
        assert [o.class_name for o in warm_row.objects] == [
            d["class_name"] for d in warm["detections"]
        ]


class TestCacheHitResponseContract:
    async def test_warm_response_matches_cold_except_for_documented_fields(
        self, cached_api_client: tuple[AsyncClient, FakeCache, list[object]]
    ) -> None:
        """Shape parity between the two paths.

        `request_id`, `cached`, and `created_at` are expected to differ -- they
        describe *this* request. Everything else describes the image, and must
        be byte-identical or the cache is lying.
        """
        client, _, _ = cached_api_client
        image = jpeg_bytes(seed=5)

        _, cold = await post(client, image)
        _, warm = await post(client, image)

        assert cold.keys() == warm.keys(), "the two paths returned different fields"

        expected_differences = {"request_id", "cached", "created_at"}
        differing = {k for k in cold if cold[k] != warm[k]}
        assert differing <= expected_differences, (
            f"cache changed fields it should not have: {differing - expected_differences}"
        )

    async def test_created_at_is_refreshed_not_replayed(
        self, cached_api_client: tuple[AsyncClient, FakeCache, list[object]]
    ) -> None:
        """A warm response dates itself, not the original computation.

        Replaying the original timestamp alongside a brand-new request_id would
        also disagree with the history row, which the database stamps now().
        """
        client, _, _ = cached_api_client
        image = jpeg_bytes(seed=6)

        _, cold = await post(client, image)
        _, warm = await post(client, image)

        assert warm["created_at"] >= cold["created_at"]

    async def test_a_cache_hit_does_not_run_inference(
        self, cached_api_client: tuple[AsyncClient, FakeCache, list[object]]
    ) -> None:
        """The point of the cache. Persisting on a hit must not have cost us this."""
        client, _, _ = cached_api_client
        image = jpeg_bytes(seed=7)

        await post(client, image)
        hits_before = client._transport.app.state.detector.call_count  # type: ignore[attr-defined]
        await post(client, image)
        hits_after = client._transport.app.state.detector.call_count  # type: ignore[attr-defined]

        assert hits_after == hits_before, "warm path invoked the detector"

    async def test_different_parameters_are_not_conflated(
        self, cached_api_client: tuple[AsyncClient, FakeCache, list[object]]
    ) -> None:
        """persist is not in the key, but thresholds are."""
        client, cache, _ = cached_api_client
        image = jpeg_bytes(seed=8)

        await client.post(
            "/api/v1/detect/image",
            files={"image": ("a.jpg", image, "image/jpeg")},
            data={"confidence_threshold": "0.30"},
        )
        await client.post(
            "/api/v1/detect/image",
            files={"image": ("a.jpg", image, "image/jpeg")},
            data={"confidence_threshold": "0.80"},
        )
        assert len(cache.store) == 2, "thresholds change the result; keys must differ"

        # Same everything, only persist differs -> one key, because persist
        # changes what we do with the answer, not what the answer is.
        before = len(cache.store)
        await post(client, jpeg_bytes(seed=9), persist=True)
        await post(client, jpeg_bytes(seed=9), persist=False)
        assert len(cache.store) == before + 1
