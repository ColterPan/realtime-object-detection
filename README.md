# Real-Time Object Detection System

Object detection over images, video, and live webcam. FastAPI + ONNX Runtime
backend, React/TypeScript frontend, PostgreSQL persistence, Celery video
pipeline, Prometheus + Grafana observability — the whole stack comes up with one
command.

```bash
docker compose up -d                          # core stack
docker compose --profile observability up -d  # + Prometheus & Grafana
```

| | |
|---|---|
| **App** | http://localhost:3000 |
| **API docs** (interactive) | http://localhost:3000/docs |
| **Grafana** (`admin` / `admin`) | http://localhost:3001 → Detection → Object Detection |
| **Prometheus** | http://localhost:9090 |

Two ways to detect: **upload an image** (server-side inference, persisted to
Postgres) or **live webcam** (runs entirely in your browser — no frames are
uploaded, and the server's capacity is untouched no matter how many people are
watching).

---

## Measured performance

Every number here was measured by
[`backend/scripts/benchmark.py`](backend/scripts/benchmark.py) on the
development machine. None are vendor claims.

**Hardware:** Intel i7-1165G7 (4 cores / 8 threads, 15 W), 15.7 GB RAM, Windows
11, **CPU only**. **Model:** yolov8n @ 640px, ONNX opset 12.

| Stage | p50 | p95 | p99 |
|---|---:|---:|---:|
| Preprocess | 8.2 ms | 14.5 ms | 18.1 ms |
| **Inference** | **68.9 ms** | **113.5 ms** | **134.7 ms** |
| Postprocess | 2.5 ms | 5.2 ms | 14.1 ms |
| **Total** | **81.1 ms** | **125.2 ms** | **163.5 ms** |

| | |
|---|---|
| Throughput (single stream) | **12.0 FPS** |
| Sustained, 45 s continuous | 11.5 FPS — only **+3.3 %** thermal drift |
| Process RSS | **135 MB** |
| Model load / size | 53 ms / 12.3 MB |
| In-browser inference (Chromium, WASM, 4 threads) | **238 ms**, model load 723 ms |
| yolov8s / yolov8m (server) | 185 ms · 5.3 FPS / 561 ms · 1.7 FPS |
| Runtime image | API 784 MB, frontend 75 MB |

**Target was p95 < 200 ms. Measured 125.2 ms — met with 37 % headroom.**

Two predictions made before measuring were wrong, and are corrected here rather
than quietly dropped:

- **Memory.** I argued a `<100 MB` footprint was unreachable and budgeted
  600 MB. Actual is **135 MB**. The original spec's instinct was closer to right
  than my pushback against it.
- **Thermal throttling.** Flagged as a risk for a 15 W laptop part. Measured at
  **+3.3 %** over 45 s of continuous inference — real, but immaterial.

### Browser vs server, on the same image

The browser runs the *same* `.onnx` file the server does:

| | person | person | person | bus | person |
|---|---:|---:|---:|---:|---:|
| Server (native ORT) | 0.8902 | 0.8833 | 0.8784 | 0.8434 | 0.4363 |
| Browser (WASM) | 0.8909 | 0.8840 | 0.8783 | 0.8406 | 0.4313 |

Sub-0.005 drift, entirely from canvas resampling vs `cv2.resize`. This is
verified continuously by a [parity test](frontend/tests/parity.test.ts).

---

## Architecture

```
                       ┌────────────────────────────┐
  webcam ──────────────▶  Browser (onnxruntime-web) │  in-browser inference
                       │  same yolov8n.onnx         │  0 server cost, 0 upload
                       └────────────┬───────────────┘
                                    │ REST
                       ┌────────────▼───────────────┐
  image ───────────────▶  nginx  ──▶  FastAPI       │
  video                │  ├─ semaphore (admission)  │  503 + Retry-After when full
                       │  ├─ Redis cache (SHA-256)  │
                       │  └─ ThreadPool → ORT       │  shared InferenceSession
                       └──────┬──────────────┬──────┘
                              │              │
                    ┌─────────▼───┐   ┌──────▼──────┐
                    │ PostgreSQL  │   │    Redis    │
                    │ detections  │   │ cache+queue │
                    └─────────────┘   └──────┬──────┘
                                             │
                                      ┌──────▼──────┐
                                      │Celery worker│  async video
                                      └─────────────┘
```

**One model artifact, two runtimes.** `yolov8n.onnx` is bind-mounted into both
the API and nginx, so the browser and the server literally load the same file.
The parity test asserts the two pipelines agree — which turns duplicated
pre/post-processing from a liability into a verified property.

### Key decisions

| Decision | Rationale |
|---|---|
| ONNX Runtime, not PyTorch | 784 MB image instead of ~4–6 GB. `ultralytics` is a dev-only export tool, never imported at runtime. [ADR-0001](docs/adr/0001-onnx-runtime-cpu.md) |
| CPU-only, deliberately | `get_available_providers()` reports `CPUExecutionProvider` only on this hardware (2 GB MX350, 2022 driver). GPU fallback code would be untestable. |
| Bounded concurrency, fast rejection | One inference saturates all 4 cores. Requests are admission-controlled by a semaphore and shed with 503 rather than queued indefinitely. [ADR-0002](docs/adr/0002-bounded-concurrency.md) |
| Webcam runs client-side | Server capacity is ~12 FPS *total*. Moving webcam inference to the viewer's CPU makes it scale to unlimited concurrent users at zero server cost. |
| Class-aware NMS *by default*, agnostic on request | Agnostic NMS would delete a person standing in front of a bus. But the opposite failure — one out-of-vocabulary object collecting five conflicting labels — is just as real, so it is a per-request option. |
| Three selectable models | Nano/Small/Medium, loaded lazily. Measured, not estimated: 56 / 185 / 561 ms. |
| Content-addressed cache | Key is SHA-256(bytes) + model + thresholds, so cache invalidation cannot exist — different input is simply a different key. |
| Cache and rate limiter fail **open** | A dead cache must degrade performance, never availability. |

---

## API

Full interactive docs at `/docs`. Summary:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/detect/image` | Detect in an image. 503 + `Retry-After` when saturated |
| `POST` | `/api/v1/detect/video` | Queue a video → 202 + task id |
| `GET` | `/api/v1/detect/video/{id}/progress` | Poll progress |
| `GET` | `/api/v1/detect/video/{id}/result` | Fetch the finished analysis |
| `GET` | `/api/v1/detections` | Paginated history. Filter by `request_id`, `source_type`, `class_name`, `min_objects`, date range |
| `GET` | `/api/v1/detections/{id}` | One detection in full |
| `DELETE` | `/api/v1/detections/{id}` | Erase (GDPR-style) |
| `GET` | `/api/v1/statistics` | Aggregates, percentiles, time series |
| `GET` | `/api/v1/health` · `/health/live` | Deep check · liveness probe |
| `GET` | `/metrics` | Prometheus scrape |

Every error uses one envelope, with a stable machine-readable code:

```json
{ "error_code": "CAPACITY_EXCEEDED", "message": "...", "request_id": "3bb7c188..." }
```

`503 CAPACITY_EXCEEDED` is **backpressure working as designed**, not a fault.
The client should honour `Retry-After`; the bundled frontend already does.

---

## Development

### Prerequisites
Python 3.12, Node 20, Docker Desktop.

### Backend
```bash
cd backend
python -m venv .venv && .venv/Scripts/activate   # source .venv/bin/activate on Unix
pip install -r requirements-dev.txt              # ~600 MB, no torch
pytest tests -q
python scripts/benchmark.py --image tests/fixtures/golden/bus.jpg
```

### Frontend
```bash
cd frontend
npm install
npm run dev            # http://localhost:5173, proxies /api and /models
npx vitest run         # unit + cross-language parity
npx playwright test    # E2E (needs `docker compose up -d`)
```

### Dependency layout

Three files, split by what each job actually needs:

| File | Size | Contents |
|---|---|---|
| `requirements.txt` | ~350 MB | Runtime only. **Must never contain torch** |
| `requirements-dev.txt` | ~600 MB | + pytest, ruff, mypy, locust. All development and CI |
| `requirements-export.txt` | ~2 GB | + `ultralytics`/torch. Only to regenerate `models/*.onnx` |

Model weights are not committed. Generate them once:

```bash
pip install -r requirements-export.txt
python scripts/export_model.py
```

> **Tip for cloud-synced folders (OneDrive, Dropbox, iCloud).** A Python venv
> is ~1.4 GB across ~47,000 files. Syncing that causes locked-file failures
> during `pip install` and can exhaust a storage quota on its own. Keep
> `backend/.venv` outside the synced tree. On Windows a directory junction
> works well, since OneDrive does not follow them:
>
> ```powershell
> New-Item -ItemType Junction -Path backend\.venv -Target C:\venvs\detection
> ```

---

## Testing

```bash
cd backend  && pytest tests -q                   # 273 tests (needs the stack for 28)
cd frontend && npx vitest run                    # 33 tests
cd frontend && npx playwright test               # 9 browser tests
```

**273 backend · 33 frontend · 9 browser E2E.** `detection_service.py` — the
admission-control core — is at 99 % coverage.

Line coverage over `app/` is **71.7 %**, and that figure is worth reading
carefully rather than comparing to a target. Coverage is collected from the
local pytest process, but 28 of these tests drive the stack over HTTP, so the
code they exercise runs *inside the container* and scores zero here.
`cache_service.py` reads 50 % and `workers/tasks.py` reads 0 % for exactly that
reason — both are covered, just not by a process this report can see. Chasing
the number by mocking Redis and Celery would raise it while testing less.

28 of the backend tests run against a **live stack** and skip when it is down.
The history and statistics endpoints *are* their SQL — `percentile_cont`,
`date_trunc`, an EXISTS subquery that must not duplicate rows — and a stubbed
session would only assert that the code calls methods, not that the queries are
right. CI covers the same ground in its `docker` job.

The suite is weighted toward pure functions, golden-file regressions, and
cross-language parity, because that is where coverage carries information.
Specific regressions pinned by name:

- **Class-agnostic NMS reappearing** — would silently delete the people standing
  in front of the bus.
- **A YOLOv5-style objectness multiply reappearing** — would drag confidences
  from ~0.89 to ~0.79 and look like a bad model.
- **Boxes left in letterboxed 640×640 space** — the classic coordinate bug.
- **Python↔TypeScript divergence** — the parity suite feeds the exact tensor
  Python produced through the TypeScript pipeline and asserts identical classes,
  confidences to 5 decimals, and boxes to 0.01 px, across 8 letterbox edge cases.

### Bugs these tests actually caught

Worth listing, because they are the argument for the tests existing:

| Bug | How it would have presented |
|---|---|
| `np.clip(arr[:, [0,2]], out=...)` was a silent no-op — fancy indexing returns a copy | Boxes never clipped to image bounds |
| `Math.round(-0.1)` is `-0` in JS but `0` in Python | Sub-pixel box drift between browser and server |
| SQLAlchemy `Row.count` returned the tuple **method**, shadowing a labelled column | Nonsense percentages in `/statistics` |
| Placeholder-secret guard used `change_me`; the default was `change-me` | The insecure JWT default would have passed the production check |
| nginx cached the API's IP forever (`proxy_pass` with a literal hostname) | **502 on every deploy** until nginx was manually restarted |
| nginx served `.mjs` as `application/octet-stream` | Browsers refuse module scripts → ORT dies with "no available backend found" |
| API's Celery broker defaulted to `localhost` | Every video upload failed with connection refused |
| Frontend healthcheck used `localhost` (→ `::1`) against an IPv4-only listener | 141 consecutive failures on a container serving traffic fine |
| Worker healthcheck used exec-form `CMD` with `$HOSTNAME` | Same: unhealthy container, working service |
| Speed guidance in the model registry was **guessed** (2.5× / 6×) | Real cost is 3.3× / 10× — corrected to measured values |
| A cache hit skipped persistence, so `persist=true` after any `persist=false` wrote no row | 200 OK returning a `request_id` that resolves to nothing |
| `/statistics` percentages divided by the top-10 slice, not all objects | Every class overstated whenever >10 classes were present |

The middle five were only reachable by running the real stack — none would have
been caught by unit tests.

The last two are the same shape as each other and worth naming: **a second code
path that a later change never reached.** The cache-hit branch had no coverage
at all, because the fast test suite never put a cache in `app.state`. Both
paths now persist through one function built from the response object, so the
next field added is stored by both automatically — the divergence is closed
structurally, not by remembering to edit two places.

---

## Getting good results (read this before filing an accuracy bug)

Two things dominate detection quality, and they are different problems.

### 1. The confidence threshold

Below roughly **0.20**, YOLO returns mostly noise — dozens of 9–15 % boxes that
are the model saying *"probably nothing, but here's a guess."* Measured on the
reference image:

| Threshold | yolov8n | yolov8s | yolov8m |
|---|---|---|---|
| 0.05 | 7 objects (+handbag) | 10 objects (+tie, +potted plant) | 8 objects (+tie, +potted plant) |
| **0.25** (default) | **4 person, 1 bus** | **4 person, 1 bus** | **4 person, 1 bus** |
| 0.50 | 3 person, 1 bus (**loses one**) | 4 person, 1 bus | 4 person, 1 bus |

At the default all three models agree and are correct. At 0.05 every one of them
produces junk. The UI floor is 0.10 and it warns below 0.20.

That last row is the actual argument for the larger models: they hold detections
at high thresholds that Nano drops.

### 2. The model only knows 80 things

Every COCO model recognises exactly **80 classes** — people, vehicles, animals,
food, and common household/office objects. That is the entire vocabulary.

An object outside that set **cannot** be labelled correctly by any of them. Shown
a suspension trainer, the nearest classes YOLO has are literally `tie` and
`scissors`, so that is what you get, at low confidence. No threshold, no model
size, and no amount of tuning fixes this — only training on a dataset that
contains the object would.

Two controls make that case *presentable* rather than correct:

- **"One label per object"** (`class_agnostic=true`) — suppresses overlapping
  boxes across classes, so an ambiguous object gets one best guess instead of
  five conflicting ones stacked on top of each other.
- **`classes=person,car`** — restrict output to classes you actually care about.
  Unknown names are rejected rather than silently ignored, because a typo like
  `peson` would otherwise filter everything out and look like a model failure.

---

## Observability

`docker compose --profile observability up -d`, then Grafana at
http://localhost:3001.

Metrics are deliberately few; each answers a question someone would ask during
an incident:

| Metric | Question |
|---|---|
| `http_requests_total` | Is it up, and serving errors? |
| `inference_duration_seconds` | Is it slow, and at which stage? |
| `inference_rejected_total` | Is it shedding load? |
| `inference_in_flight` / `_capacity` | Is it saturated right now? |
| `cache_operations_total` | Is the cache doing anything? |

Histogram buckets straddle the **measured** p50/p95 rather than using library
defaults, which would put nearly every observation in one bucket.

**Not collected:** GPU memory (there is no GPU) and per-class detection counters
(80 classes × labels is a cardinality trap; that question belongs to
`/statistics`, backed by Postgres).

Alert rules deliberately **exclude** 503s — those are admission control working
correctly, and paging on correct behaviour is how alert fatigue starts.

---

## Licensing — read before reusing

**This project is AGPL-3.0** ([LICENSE](LICENSE)), and that is not a free choice.

YOLOv8 weights from Ultralytics are AGPL-3.0. **Exporting them to ONNX does not
change their license.** The AGPL is viral over network use: running a modified
version as a public service obliges you to publish the source. Fine for an
open-source portfolio project; a genuine problem for closed commercial use.

If you need a permissive license, all inference sits behind the `Detector`
Protocol in [`backend/app/ml/detector.py`](backend/app/ml/detector.py). Swapping
to an Apache-2.0 model (RT-DETR, YOLOX) means writing one class implementing
that Protocol — no service-layer changes.

---

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| **0 — Foundation** | Repo, tooling, ONNX export, inference core, benchmark gate | **Complete** |
| **1 — MVP** | `/detect/image`, Postgres + Alembic, structlog, React UI, Compose | **Complete** |
| **2 — Webcam + Video** | In-browser inference + parity, Celery video, history, stats, cache, rate limiting | **Complete** |
| **3 — Hardening** | Prometheus + provisioned Grafana, CI, docs | **Complete** |
| **4 — Advanced** | JWT auth, WebSocket progress, multi-model registry, batch processing | Planned |
