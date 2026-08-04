# Real-Time Object Detection System

Production-grade object detection over images, video files, and live webcam.
FastAPI + ONNX Runtime backend, React/TypeScript frontend, PostgreSQL persistence,
Celery video pipeline, Prometheus metrics — all runnable with `docker compose up`.

> **Status: Phase 1 complete.** `docker compose up` gives a working stack:
> upload an image in the browser, see boxes drawn on it, and find the result in
> Postgres. Webcam and video land in Phase 2. See [Roadmap](#roadmap).

```bash
docker compose up -d      # then open http://localhost:3000
```

---

## Measured performance

Every number below was measured on the development machine by
[`backend/scripts/benchmark.py`](backend/scripts/benchmark.py). None are vendor
claims or estimates. Reproduce with:

```bash
python scripts/benchmark.py --image tests/fixtures/golden/bus.jpg \
    --iterations 100 --warmup 15 --duration-mode 45
```

**Hardware:** Intel i7-1165G7 (4 physical / 8 logical cores, 15 W), 15.7 GB RAM,
Windows 11, CPU-only.
**Model:** yolov8n @ 640px, ONNX opset 12, 4 intra-op threads.
**Input:** 810×1080 photograph, 5 objects detected.

| Stage | p50 | p90 | p95 | p99 |
|---|---:|---:|---:|---:|
| Preprocess | 8.2 ms | 12.4 ms | 14.5 ms | 18.1 ms |
| **Inference** | **68.9 ms** | **100.3 ms** | **113.5 ms** | **134.7 ms** |
| Postprocess | 2.5 ms | 4.8 ms | 5.2 ms | 14.1 ms |
| **Total** | **81.1 ms** | **114.2 ms** | **125.2 ms** | **163.5 ms** |

| | |
|---|---|
| Single-stream throughput | **12.0 FPS** |
| Sustained (45 s continuous) | 11.5 FPS — only **+3.3 %** drift, i.e. negligible thermal throttling |
| Process RSS | **135 MB** |
| Model load time | 53 ms |
| Model size | 12.3 MB |

### Verdict against the target

The target was **p95 < 200 ms** (stretch) / **< 500 ms** (ceiling) per frame on CPU.

**Measured p95 = 125.2 ms — the stretch target is met with 37 % headroom.**
No SLO rewrite required. The performance budget in
[`.env.example`](.env.example) is sized against these numbers.

Two predictions made before measuring turned out to be wrong, both in the
project's favour, and are corrected here rather than quietly dropped:

- **Memory.** The design doc argued a `<100 MB` footprint was unreachable and
  budgeted 600 MB. Actual is **135 MB** for the inference process. The original
  spec's instinct was closer to right than the pushback against it. The budget is
  revised to 400 MB for the full API process (which additionally loads SQLAlchemy,
  asyncpg, and Celery) and will be re-measured in Phase 1.
- **Thermal throttling.** Flagged as a risk for a 15 W laptop part. Measured at
  **+3.3 %** over 45 seconds of continuous inference — real but immaterial.

### Why this justifies in-browser webcam inference

12 FPS is the server's total capacity for **one** webcam stream. A second
concurrent viewer roughly halves it. Running the same `.onnx` client-side via
`onnxruntime-web` moves that cost to the viewer's own CPU, so webcam detection
scales to unlimited concurrent users at zero server cost. The server is reserved
for uploads, batch video, and history. See
[ADR-0002](docs/adr/0002-bounded-concurrency.md).

---

## Architecture

```
                       ┌────────────────────────────┐
  webcam ──────────────▶  Browser (onnxruntime-web) │  in-browser inference
                       │  same yolov8n.onnx         │  ~0 ms network, 0 server cost
                       └────────────┬───────────────┘
                                    │ REST (uploads, history, stats)
                       ┌────────────▼───────────────┐
  image / video ───────▶  FastAPI                   │
                       │  ├─ semaphore (admission)  │  503 + Retry-After when full
                       │  └─ ThreadPool → ORT       │  shared InferenceSession
                       └──────┬──────────────┬──────┘
                              │              │
                    ┌─────────▼───┐   ┌──────▼──────┐
                    │ PostgreSQL  │   │    Redis    │
                    │ detections  │   │ cache/queue │
                    └─────────────┘   └──────┬──────┘
                                             │
                                      ┌──────▼──────┐
                                      │Celery worker│  async video processing
                                      └─────────────┘
```

**One model artifact, two runtimes.** `yolov8n.onnx` is consumed by both the
Python backend and the browser. A parity test (Phase 2) asserts both pipelines
agree on a golden image within an IoU tolerance, which converts the duplicated
pre/post-processing from a liability into a verified property.

### Key decisions

| Decision | Rationale |
|---|---|
| ONNX Runtime, not PyTorch | Measured **784 MB** runtime image instead of ~4–6 GB with torch. `ultralytics` is a dev-only export tool and is never imported at runtime. [ADR-0001](docs/adr/0001-onnx-runtime-cpu.md) |
| CPU-only, deliberately | The available GPU is a 2 GB MX350 on a 2022 driver. `onnxruntime.get_available_providers()` reports `CPUExecutionProvider` only. GPU fallback code would be untestable on this hardware. |
| Bounded concurrency + fast rejection | One inference saturates all 4 cores. Requests are admission-controlled by a semaphore and rejected with 503 rather than queued indefinitely. [ADR-0002](docs/adr/0002-bounded-concurrency.md) |
| Class-aware NMS | OpenCV's `NMSBoxes` is class-agnostic and would suppress a person standing in front of a bus. Solved by offsetting boxes into per-class coordinate bands. |
| yolov8n as default | The only variant meeting the latency target on this CPU; yolov8m measures ~3–5× slower. s/m remain selectable. |

---

## Quick start

### Prerequisites
Python 3.10+, Node 20+, Docker Desktop. Verified on Python 3.12.10 / Node 20.20.2.

### Backend

```bash
cd backend
python -m venv .venv
.venv/Scripts/activate          # Windows;  source .venv/bin/activate on Unix

pip install -r requirements-dev.txt   # ~600 MB, no torch
pytest tests/unit -q                  # 70 tests
python scripts/benchmark.py --image tests/fixtures/golden/bus.jpg
```

### Dependency layout

Three files, split by what each job actually needs:

| File | Size | Contents |
|---|---|---|
| `requirements.txt` | ~350 MB | Runtime only. **Must never contain torch** — verify with `pip list \| grep -i torch` |
| `requirements-dev.txt` | ~600 MB | Runtime + pytest, ruff, mypy, locust. Enough for all development and CI |
| `requirements-export.txt` | ~2 GB | Adds `ultralytics`/torch. Needed **only** to regenerate `models/*.onnx` |

Model weights are not committed. To generate them:

```bash
pip install -r requirements-export.txt
python scripts/export_model.py
```

You only ever need this once — the resulting `.onnx` is what both the backend
and the browser consume thereafter.

### A note on where the virtualenv lives

This project sits inside a OneDrive-synced folder. A Python venv is ~1.4 GB
across ~47,000 files, and syncing that causes locked-file failures mid-install,
corrupted environments, and quota exhaustion.

`backend/.venv` is therefore a **directory junction** pointing to
`C:\dev\venvs\object-detection`. OneDrive does not follow junctions, so the
environment is invisible to sync while still appearing exactly where every tool
expects it. Nothing about the normal workflow changes.

Recreate it if it is ever lost:

```powershell
New-Item -ItemType Junction -Path backend\.venv -Target C:\dev\venvs\object-detection
```

If VS Code reports packages as missing, its interpreter selection is stale:
**Ctrl+Shift+P → Python: Select Interpreter →** `backend\.venv\Scripts\python.exe`.

### Configuration

```bash
cp .env.example .env
```

Every variable is validated at startup — the app refuses to boot on a missing or
malformed value rather than failing on the first request. Never commit `.env`.

---

## Testing

```bash
pytest tests/unit -q                              # fast, no I/O
pytest --cov=app --cov-report=term-missing        # coverage
ruff check . && mypy app                          # lint + types
```

Current: **186 backend tests (86.2 % coverage), 16 frontend unit tests, 4 browser
E2E tests.** `app/services/detection_service.py` — the admission-control core —
is at 100 %.

```bash
pytest tests -q                      # backend: 186 tests
cd ../frontend && npx vitest run     # frontend: 16 tests
npx playwright test                  # E2E: needs `docker compose up -d`
```

The suite is weighted toward pure functions and one golden-file regression test,
because that is where coverage carries information. The golden test runs the real
model on a reference photograph and asserts against externally verifiable ground
truth (one bus, four people) rather than against whatever the code last emitted.

It also pins three specific regressions:
- Class-agnostic NMS reappearing (would delete the people behind the bus)
- A YOLOv5-style objectness multiply reappearing (would drag confidences ~0.88 → ~0.7)
- Boxes left in letterboxed 640×640 space instead of original image coordinates

---

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| **0 — Foundation** | Repo, tooling, ONNX export, inference core, benchmark gate | **Complete** |
| **1 — MVP** | `/detect/image`, Postgres + Alembic, structlog, React upload UI, Docker Compose | **Complete** |
| **2 — Webcam + Video** | In-browser inference + parity test, Celery video pipeline, history/stats, export, rate limiting | Planned |
| **3 — Hardening** | Prometheus + provisioned Grafana, 85 % coverage, load tests, CI, docs | Planned |
| **4 — Advanced** | JWT auth, WebSocket progress, multi-model registry, batch, E2E | Planned |

---

## Licensing — read before reusing

**This project is AGPL-3.0** ([LICENSE](LICENSE)), and that is not a free choice.

YOLOv8 weights from Ultralytics are AGPL-3.0. **Exporting them to ONNX does not
change their license.** The AGPL is viral over network use: running a modified
version as a public service obliges you to publish the source. That is fine for an
open-source portfolio project, and a genuine problem for closed commercial use.

If you need a permissive license, all inference sits behind the `Detector`
Protocol in [`backend/app/ml/detector.py`](backend/app/ml/detector.py). Swapping
to an Apache-2.0 model (RT-DETR, YOLOX) means writing one new class implementing
that Protocol — no service-layer changes.

Model weights are **not** committed to this repository. Regenerate them with
`python scripts/export_model.py`.
