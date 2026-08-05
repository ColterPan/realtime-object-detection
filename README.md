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
| Class-aware NMS | OpenCV's `NMSBoxes` is class-agnostic and would delete a person standing in front of a bus. |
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
| `GET` | `/api/v1/detections` | Paginated, filterable history |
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

### A note on the virtualenv

This project lives in a OneDrive-synced folder. A venv is ~1.4 GB across ~47,000
files, and syncing that causes locked-file failures mid-install and quota
exhaustion. `backend/.venv` is therefore a **directory junction** to
`C:\dev\venvs\object-detection`; OneDrive does not follow junctions, so the
environment is invisible to sync while appearing exactly where tools expect it.

```powershell
# recreate if lost
New-Item -ItemType Junction -Path backend\.venv -Target C:\dev\venvs\object-detection
```

If VS Code reports packages as missing, its interpreter is stale:
**Ctrl+Shift+P → Python: Select Interpreter →** `backend\.venv\Scripts\python.exe`.

---

## Testing

```bash
cd backend  && pytest tests -q                   # 203 tests
cd frontend && npx vitest run                    # 33 tests
cd frontend && npx playwright test               # 9 browser tests
```

**203 backend · 33 frontend · 9 browser E2E.** `detection_service.py` — the
admission-control core — is at 100 % coverage.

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

The last five were only reachable by running the real stack — none would have
been caught by unit tests.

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
