# ADR-0002: Bounded inference concurrency with fast rejection

- **Status:** Accepted
- **Date:** 2026-08-04
- **Phase:** 0 (design) / 1 (implementation)

## Context

The requirement says "handle 5+ concurrent requests" and a draft load test
asserted 99 % success at 100 concurrent requests. Measurements make the shape of
the problem concrete:

- Single-stream pipeline latency: **p50 81 ms, p95 125 ms**
- Single-stream throughput: **12.0 FPS**
- Hardware: **4 physical cores**, configured `intra_op_num_threads=4`

One inference already uses every core. Adding a second concurrent inference does
not double throughput — the two contend for the same 4 cores and each slows down.
Aggregate throughput is roughly flat past ~2 in-flight inferences; only latency
grows.

So 100 concurrent requests on this hardware cannot mean 100 simultaneous
inferences. It can only mean 100 requests *queued* behind ~2 workers. At 81 ms
each, the 100th request waits ~4 seconds. Asserting 99 % success at that
concurrency measures queue depth, not capability.

Two failure modes have to be avoided:

1. **Blocking the event loop.** `session.run()` is synchronous and CPU-bound.
   Calling it directly in an `async def` handler stalls *every* concurrent
   request, including health checks — the server appears wholly dead under load.
2. **Unbounded queueing.** Accepting every request and queueing it converts
   overload into growing latency and memory until something dies. A client that
   has already timed out is still holding a slot.

## Decision

**One shared `InferenceSession`, a bounded thread pool, a semaphore for
admission control, and 503 rejection instead of unbounded queueing.**

```
async endpoint
   └─ await semaphore.acquire()  ← timeout INFERENCE_ACQUIRE_TIMEOUT_SECONDS
        │                          on timeout → 503 + Retry-After
        └─ loop.run_in_executor(ThreadPoolExecutor(max_workers=2), detect)
             └─ session.run()    ← releases the GIL; real parallelism
```

Three parts, each load-bearing:

1. **One shared session.** Sessions are expensive to build (53 ms) and each holds
   its own memory arena. `InferenceSession.run()` is thread-safe, so one instance
   serves all requests.
2. **A bounded `ThreadPoolExecutor` via `run_in_executor`.** Keeps the event loop
   free. Threads (not processes) work here specifically because ORT releases the
   GIL inside `run()` — this would be pointless for pure-Python CPU work.
3. **A semaphore with an acquire timeout.** Caps in-flight work at
   `INFERENCE_MAX_CONCURRENT` (2, matching physical capacity). Over capacity,
   requests wait briefly, then get **503 + `Retry-After`**.

Configured in `.env.example`: `ORT_INTRA_OP_THREADS=4`,
`INFERENCE_MAX_WORKERS=2`, `INFERENCE_MAX_CONCURRENT=2`,
`INFERENCE_ACQUIRE_TIMEOUT_SECONDS=5`.

### The load test is retargeted accordingly

20 concurrent requests, and **503 responses count as correct behaviour, not
failures.** The assertions are:

- zero 500s and zero timeouts
- every 200 response is a valid detection
- 503s carry a `Retry-After` header
- p95 latency for *accepted* requests stays within budget

A load test that demands 100 simultaneous inferences from 4 cores is testing the
hardware, not the software.

## Consequences

**Positive**

- The service degrades predictably. Under overload it sheds load at a known
  boundary instead of collapsing into timeouts.
- Health checks and metrics stay responsive while inference is saturated, because
  the event loop is never blocked.
- `Retry-After` gives clients an actionable signal; a queue that eventually times
  out does not.
- In-flight count and rejection count become real Prometheus gauges (Phase 3).

**Negative**

- Clients must handle 503. Documented in the API reference; the frontend applies
  exponential backoff.
- Peak throughput is deliberately capped below what an unbounded queue would
  *appear* to offer under a burst. This is the intended trade.
- The tuning constants are hardware-specific. They are configuration, not
  constants in code, and `scripts/benchmark.py` re-derives them for a new machine.

**Follow-up**

Phase 2's webcam path sidesteps this entirely by running inference in the
browser, so live video never consumes a server inference slot. See ADR-0001 and
the README.

## Amendment (Phase 1) — decoding must sit behind the gate

The first implementation decoded the uploaded image in the route handler, then
called the service. Load testing showed rejections costing *more* than accepted
work (1000 ms vs 906 ms), which is backwards.

Two defects, both invisible without a real concurrent test:

1. **Decode ran before admission control**, so the server paid full JPEG decode
   cost for every request it was about to reject.
2. **Decode ran on the event loop.** `cv2.imdecode` is CPU-bound. Only inference
   had been moved to the thread pool, so decoding still blocked every other
   request — the exact failure this ADR was written to prevent, reintroduced one
   layer up.

Validation is now split by cost:

* `validate_image_header` — magic bytes and declared dimensions, microseconds,
  no pixels decoded. Runs **before** admission, so malformed uploads are
  rejected without consuming a slot.
* `decode_pixels` + inference — both run **inside** the slot, in the thread pool,
  via `DetectionService.detect_encoded`.

Measured effect at 30 concurrent, capacity 2:

| | accepted median | rejected median |
|---|---:|---:|
| Before | 906 ms | 1000 ms |
| After | 562 ms | 687 ms |

Both improved ~35%, confirming the event loop had been blocked.

**How this is verified.** Two earlier attempts at an assertion were wrong:

* Comparing rejected against accepted latency proves nothing — rejections are
  dominated by the fixed acquire timeout, accepted requests by real work.
* Comparing a large file against a small file conflates upload transfer,
  hashing, and decode. That version reported a 4.9x difference that was almost
  entirely upload cost.

The controlled test holds **bytes** roughly constant (385 KB vs 88 KB) while
varying **pixels** by 133x (12.0 MP vs 0.09 MP), since only decode tracks pixel
count. Result: **656 ms vs 656 ms — 1.00x.** Rejection cost is flat across a
133x decode-work difference, which is what proves no decode occurs before
admission. See `tests/load/test_backpressure.py`.
