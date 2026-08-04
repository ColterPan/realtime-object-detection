"""Backpressure verification for the admission-control design.

Asserts the behaviour claimed in docs/adr/0002-bounded-concurrency.md. The key
inversion from a conventional load test: **503 is a pass, not a failure.**
Shedding load at a known boundary is the designed behaviour; what would be a
real failure is a 500, a timeout, or a hang.

Run against a live server (not part of the default suite):

    # terminal 1 -- tightened timeout so the reject path is reachable
    INFERENCE_ACQUIRE_TIMEOUT_SECONDS=0.4 uvicorn app.main:app --port 8000

    # terminal 2
    pytest tests/load/test_backpressure.py -v -m load
"""

from __future__ import annotations

import asyncio
import statistics
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

BASE_URL = "http://127.0.0.1:8000"
IMAGE = Path(__file__).resolve().parents[1] / "fixtures" / "golden" / "bus.jpg"

pytestmark = [
    pytest.mark.load,
    pytest.mark.skipif(not IMAGE.is_file(), reason="golden fixture missing"),
]


@dataclass(frozen=True, slots=True)
class Result:
    status: int
    elapsed_ms: float
    retry_after: str | None


async def fire_one(client: httpx.AsyncClient, payload: bytes) -> Result:
    start = asyncio.get_running_loop().time()
    response = await client.post(
        "/api/v1/detect/image",
        files={"image": ("bus.jpg", payload, "image/jpeg")},
    )
    elapsed = (asyncio.get_running_loop().time() - start) * 1000
    return Result(
        status=response.status_code,
        elapsed_ms=elapsed,
        retry_after=response.headers.get("retry-after"),
    )


async def run_burst(count: int) -> list[Result]:
    payload = IMAGE.read_bytes()
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=60.0) as client:
        return await asyncio.gather(*(fire_one(client, payload) for _ in range(count)))


def _encode_many_pixels_few_bytes() -> bytes:
    """12 MP JPEG that compresses small, because it is nearly solid colour."""
    import cv2
    import numpy as np

    image = np.full((4000, 3000, 3), 128, dtype=np.uint8)
    image[::97, :] = 200  # faint texture so the encoder produces a real file
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok, "failed to encode test JPEG"
    return bytes(buffer)


def _encode_few_pixels_many_bytes() -> bytes:
    """0.09 MP JPEG that compresses poorly, because it is pure noise."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed=7)
    image = rng.integers(0, 255, size=(300, 300, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok, "failed to encode test JPEG"
    return bytes(buffer)


async def _rejection_latencies(payload: bytes, count: int = 30) -> list[float]:
    """Fire a burst and return the latencies of the rejected requests only."""
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=60.0) as client:
        results = await asyncio.gather(
            *(fire_one(client, payload) for _ in range(count))
        )
    return [r.elapsed_ms for r in results if r.status == 503]


async def server_is_up() -> bool:
    try:
        async with httpx.AsyncClient(base_url=BASE_URL, timeout=3.0) as client:
            return (await client.get("/api/v1/health/live")).status_code == 200
    except httpx.HTTPError:
        return False


@pytest.fixture(scope="module", autouse=True)
async def require_server() -> None:
    if not await server_is_up():
        pytest.skip(f"no server at {BASE_URL}")


class TestBackpressure:
    async def test_burst_produces_only_200_or_503(self) -> None:
        """No 500s and no timeouts. Every response is a deliberate outcome."""
        results = await run_burst(30)
        statuses = {r.status for r in results}
        assert statuses <= {200, 503}, f"unexpected status codes: {statuses}"

    async def test_every_rejection_carries_retry_after(self) -> None:
        """A 503 without Retry-After gives the client nothing to act on."""
        results = await run_burst(30)
        rejected = [r for r in results if r.status == 503]

        if not rejected:
            pytest.skip(
                "no rejections at this concurrency; lower "
                "INFERENCE_ACQUIRE_TIMEOUT_SECONDS to exercise this path"
            )

        for result in rejected:
            assert result.retry_after is not None
            assert int(result.retry_after) >= 1

    async def test_rejection_cost_is_independent_of_pixel_count(self) -> None:
        """No decode work may happen before admission control.

        Two traps this test is designed around:

        1. Comparing rejection latency against *accepted* latency proves
           nothing. Rejections are dominated by the fixed acquire timeout,
           while a request that acquired instantly did real work with no wait.

        2. Comparing a big file against a small file conflates three variables:
           upload transfer, hashing, and decoding all scale with byte size.
           An early version of this test showed a 4.9x difference that was
           almost entirely upload cost, not decode.

        The controlled comparison holds *bytes* roughly constant and varies
        *pixels* by 133x, which only decode cost tracks. Flat latency across
        that means no decode is happening before the semaphore.
        """
        many_pixels = _encode_many_pixels_few_bytes()   # 12.0 MP, ~385 KB
        few_pixels = _encode_few_pixels_many_bytes()    # 0.09 MP, ~88 KB

        many_rejects = await _rejection_latencies(many_pixels)
        await asyncio.sleep(2.0)  # let the queue drain between bursts
        few_rejects = await _rejection_latencies(few_pixels)

        if len(many_rejects) < 3 or len(few_rejects) < 3:
            pytest.skip(
                "not enough rejections; lower INFERENCE_ACQUIRE_TIMEOUT_SECONDS"
            )

        many_median = statistics.median(many_rejects)
        few_median = statistics.median(few_rejects)

        # Measured at 1.00x when correct. 2.0x leaves room for scheduling noise
        # while still failing loudly if a full 12MP decode creeps back in.
        assert many_median < few_median * 2.0, (
            f"rejection latency tracks pixel count "
            f"({few_median:.0f}ms at 0.09MP -> {many_median:.0f}ms at 12MP), "
            "which means decoding happens before admission control"
        )

    async def test_server_still_healthy_after_burst(self) -> None:
        """Overload must not leave the service damaged.

        This is what catches a leaked semaphore permit: if the counter fails to
        unwind on the reject or timeout path, capacity is permanently reduced
        and the service returns 503 forever afterwards.
        """
        await run_burst(30)
        await asyncio.sleep(1.0)

        async with httpx.AsyncClient(base_url=BASE_URL, timeout=30.0) as client:
            health = await client.get("/api/v1/health")
            assert health.status_code == 200
            assert health.json()["inference"]["in_flight"] == 0

            payload = IMAGE.read_bytes()
            after = await client.post(
                "/api/v1/detect/image",
                files={"image": ("bus.jpg", payload, "image/jpeg")},
            )
            assert after.status_code == 200
