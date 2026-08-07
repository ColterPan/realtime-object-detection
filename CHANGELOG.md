# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning is [SemVer](https://semver.org/spec/v2.0.0.html).

This project is pre-1.0: the API may change between minor versions, and
`0.x` carries no backwards-compatibility promise. Anything that would break a
caller is listed under **Changed** with the migration spelled out.

## [Unreleased]

### Fixed

- **A cache hit no longer skips persistence.** `POST /detect/image` has two
  paths that return 200 — cold, and served from the content-addressed cache.
  Persistence had been added to the cold path only, on the theory that a cache
  hit implies the original request already stored the row. That premise fails
  whenever the original ran with `persist=false`:

  ```
  POST /detect/image?persist=false   -> 200, no row, but the cache is warmed
  POST /detect/image?persist=true    -> 200 from cache, and still no row
  ```

  The caller asked to persist, was told it succeeded, and got a `request_id`
  that resolved to nothing through `GET /detections?request_id=`. Both paths now
  write through a single `_persist()` built from the response object, so the
  divergence is closed structurally rather than by remembering to edit two
  places. `persist` is deliberately **not** part of the cache key — it changes
  what happens to the result, not what the result is.

- **`/statistics` class percentages are now a share of every object in the
  window**, not of the returned top-10 slice. The old denominator forced the
  column to sum to exactly 100 and overstated every class whenever more than
  `TOP_CLASSES_LIMIT` classes were present — with 30 classes, `person: 40%`
  really meant 40% of the top ten. The column may now legitimately sum to less
  than 100; that shortfall is the tail, and it is information.

  The existing test asserted `sum <= 100.5` with a comment saying it "can be
  under 100" — correct intent, but too loose to notice the code always returned
  exactly 100. It now pins the denominator down instead.

### Changed

- **A cached response's `created_at` is the time of *that* response**, not of
  the original computation. Replaying the old timestamp alongside a fresh
  `request_id` also disagreed with the history row, which the database stamps
  `now()`. `timing` still reports the original measured cost — that is what it
  means, and `cached: true` labels it.

### Added

- `tests/integration/test_cache_persistence.py` — 8 tests covering the
  cache-hit branch, which previously had **no coverage at all**: the fast suite
  never set `app.state.cache`, so `getattr(..., "cache", None)` returned None
  and the whole branch was unreachable. Three of the eight fail against the
  previous code; the rest guard shape parity between the two paths.
- `cached_api_client` fixture and an in-memory `FakeCache` that reuses the real
  `CacheService.build_key`, so a fake that keys differently cannot pass tests
  the real cache would fail.
- `test_percentages_share_one_denominator` against the live stack, anchored on
  the largest count because `percentage` is rounded to 2dp and a small count
  implies a total within a ~1.7% band.

### Documentation

- `CONTRIBUTING.md` records two verification traps: the `mypy.exe` console shim
  exits 1 and prints nothing under Git Bash on Windows, and chaining checks with
  `;` plus `| tail` reports success regardless of exit code. The second one is
  not hypothetical — it reported green while ruff was failing, and CI caught it.
- Deduplicated the `Row.count` row in the README's caught-bugs table.

## [0.1.0] — 2026-08-06

First public release. Phases 0–3 of the roadmap complete, Phase 4 partial.

### Added

- **Inference** — YOLOv8 (n/s/m) via ONNX Runtime, CPU-only, one shared
  `InferenceSession`. Letterbox preprocessing and class-aware NMS as pure,
  golden-file-tested functions.
- **Bounded concurrency** — semaphore admission control over a
  `ThreadPoolExecutor`; saturation sheds with `503` + `Retry-After` rather than
  buffering without limit. See [ADR-0002](docs/adr/0002-bounded-concurrency.md).
- **In-browser inference** — the same `.onnx` artifact through onnxruntime-web,
  so webcam frames never leave the device and cost the server nothing. Kept
  honest by a cross-language parity suite asserting identical classes,
  confidences to 5dp, and boxes to 0.01px. See
  [ADR-0003](docs/adr/0003-in-browser-inference.md).
- **Video pipeline** — Celery + Redis, frame sampling, progress polling.
- **Persistence** — PostgreSQL via async SQLAlchemy 2.0 + Alembic, with JSONB
  and normalised rows kept deliberately redundant: JSONB replays a response
  exactly, normalised rows answer aggregate queries.
- **History and statistics** — pagination, filtering, time-bucketed series.
- **Content-addressed result cache** — keyed on SHA-256 of the bytes plus model
  and thresholds, so cache invalidation cannot exist.
- **Rate limiting** — fixed-window Redis limiter. Cache and limiter both **fail
  open**: a dead dependency degrades performance, never availability.
- **Observability** — Prometheus metrics with bounded label cardinality (route
  templates, never raw paths; a test asserts no UUID reaches a label) and
  provisioned Grafana dashboards that exist on first boot.
- **Multi-model selection** with *measured* speed guidance (56 / 185 / 561 ms),
  plus class-agnostic NMS, `max_detections`, and a class allowlist for the
  out-of-vocabulary clutter case.
- **CI** — ruff, mypy, pytest, tsc, eslint, vitest, and a Docker build that
  smoke-tests the shipped image against a reference photo.

### Known limitations

No authentication; the rate limiter trusts `X-Forwarded-For` and is only sound
behind nginx; uploads are not encrypted at rest. Stated in full in
[SECURITY.md](SECURITY.md).
