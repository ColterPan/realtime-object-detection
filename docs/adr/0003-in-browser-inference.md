# ADR-0003: Run webcam inference in the browser, not on the server

- **Status:** Accepted
- **Date:** 2026-08-05
- **Phase:** 2

## Context

The requirement is "real-time detection from a webcam". The obvious design
streams frames to the server, runs inference there, and returns boxes.

The Phase 0 benchmark makes the cost of that concrete:

- Single-stream pipeline latency: **p50 81 ms, p95 125 ms**
- Single-stream throughput: **12.0 FPS**
- Admission control caps concurrent inference at **2** (ADR-0002)

So 12 FPS is the server's capacity for **one** webcam stream, before a single
image upload is served. A second viewer roughly halves it. Five viewers make
the feature unusable for all five *and* starve the upload endpoint they share
the CPU with.

Add the network cost: a 640×480 JPEG frame is ~50 KB. At even 10 FPS that is
4 Mbit/s upstream per viewer, plus a round trip on every frame.

There is also a privacy dimension that is not merely cosmetic. Streaming webcam
frames to a server means the operator now holds video of the user's room. That
is a real obligation — retention, access control, disclosure — taken on to
deliver a feature that does not require it.

## Decision

**Run webcam inference client-side with `onnxruntime-web`, on the same
`yolov8n.onnx` the server loads.**

The `.onnx` is bind-mounted into both the API container and nginx. The browser
fetches it from `/models/yolov8n.onnx`; the API loads it from `/models`. One
file, two runtimes.

Pre- and post-processing are reimplemented in TypeScript
(`frontend/src/ml/`), mirroring `backend/app/ml/`.

The server keeps images, batch video, history, and statistics. It never sees a
webcam frame.

### The duplication problem, and what makes it acceptable

Reimplementing letterboxing and NMS in a second language is exactly the kind of
duplication that rots: the two copies drift, and the symptom is subtly different
boxes that get blamed on the model for weeks.

That is mitigated by a **cross-language parity test**
(`frontend/tests/parity.test.ts`). `backend/scripts/generate_parity_fixtures.py`
dumps the exact tensor the Python model produced for a reference image; the
TypeScript test feeds that identical tensor through its own pipeline and asserts:

- identical class ids and names
- confidences equal to 5 decimal places
- boxes equal to 0.01 px
- identical letterbox geometry across 8 edge-case dimensions

Sharing the *input* is what makes the comparison meaningful. If each side ran
its own inference, a mismatch could not be attributed to preprocessing, the
runtime, or postprocessing.

## Consequences

**Positive**

- Webcam detection scales to unlimited concurrent users at **zero** server cost.
- No video ever leaves the device. The privacy claim is architectural, not a
  policy promise.
- No per-frame network round trip.
- Measured in Chromium: 4 threads, 723 ms model load, **238 ms** inference, and
  results matching the server to within 0.005 confidence.

**Negative**

- ~13 MB of WASM plus a 12 MB model on first visit. Both are cached
  aggressively (hashed asset, `immutable`), so it is a one-time cost.
- Browser inference is ~3.5× slower than native ORT (238 ms vs 68.9 ms). Fine
  for a live preview at ~4 FPS; it is why uploads still go to the server.
- Pre/post-processing exists twice and must be changed twice. The parity test
  makes that a *loud* failure rather than a silent one.
- Requires cross-origin isolation (COOP/COEP) for multi-threaded WASM. Without
  it ORT silently falls back to single-threaded — correct, several times
  slower, nothing in the console. Asserted in an E2E test via
  `window.crossOriginIsolated`.

## Notes

Three separate misconfigurations produced the *same* ORT error, "no available
backend found", which names neither the file nor the cause:

1. Importing `onnxruntime-web` rather than `onnxruntime-web/wasm` pulls the
   WebGPU "jsep" build, which needs a different `.mjs` and a 25.6 MB `.wasm`.
2. Placing the runtime in `public/` — Vite refuses to let source import from
   there, and ORT loads its glue via dynamic import. Resolved with `?url`
   imports from node_modules instead.
3. nginx serving `.mjs` as `application/octet-stream`, which browsers reject
   for module scripts. `.mjs` is absent from nginx's default `mime.types`.

Only the third was reachable in the production image; dev worked fine, so it
would have shipped.
