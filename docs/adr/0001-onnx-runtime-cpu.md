# ADR-0001: ONNX Runtime on CPU, with PyTorch as a build-time-only dependency

- **Status:** Accepted
- **Date:** 2026-08-04
- **Phase:** 0

## Context

The system needs YOLOv8 inference. The obvious path is `ultralytics`' own
`YOLO("yolov8n.pt")` API, which is what nearly every tutorial shows.

That has two costs that only become visible later:

1. **`ultralytics` depends on `torch`.** Installed, torch is ~2.5 GB; a container
   image carrying it lands at ~4–6 GB. Every CI run, every image pull, and every
   cold start pays that.
2. **PyTorch CPU inference is slower** than ONNX Runtime for this class of model,
   because ORT applies graph-level optimizations (constant folding, operator
   fusion, static memory planning) at session-construction time.

The available GPU is an NVIDIA MX350: 2 GB VRAM, ~640 Pascal cores, on driver
511.69 (early 2022, capping around CUDA 11.6). Verified empirically:

```
>>> onnxruntime.get_available_providers()
['AzureExecutionProvider', 'CPUExecutionProvider']
```

No CUDA provider. Enabling one would mean `onnxruntime-gpu` plus a CUDA/cuDNN
runtime — multiple GB — to *possibly* match a 4-core CPU on a 2 GB card.

## Decision

**Serve with `onnxruntime` on CPU. Quarantine `ultralytics`/`torch` to
`requirements-dev.txt`, used only by `scripts/export_model.py`.**

No application module may import `ultralytics` or `torch`. Runtime dependencies
are `onnxruntime`, `opencv-python-headless`, `numpy`, `pillow`.

Consequently, letterbox preprocessing and NMS postprocessing are implemented
directly (`app/ml/preprocessing.py`, `app/ml/postprocessing.py`) rather than
inherited from the `ultralytics` `Results` object.

Corollary: **no GPU code paths.** No `gpu_memory_usage` metric, no GPU-OOM 503,
no GPU→CPU fallback. Untestable code on this hardware is speculative complexity.

## Consequences

**Positive**

- Runtime image ~500 MB instead of ~4–6 GB.
- Model load measured at **53 ms**; total pipeline p95 at **125 ms** — inside the
  200 ms stretch target.
- Process RSS measured at **135 MB**.
- The exported `.onnx` is consumed unchanged by `onnxruntime-web` in the browser.
  One artifact, two runtimes — which is what makes the parity test possible.
- Swapping to an Apache-2.0 model means implementing one `Detector` Protocol
  class, mitigating the AGPL exposure described in the README.

**Negative**

- ~200 lines of pre/post-processing are ours to own and test. Mitigated by unit
  tests plus a golden-file regression test (95.2 % coverage on `app/ml`).
- Pre/post-processing is duplicated in TypeScript for the browser. Mitigated by
  the Phase 2 parity test.
- Adding GPU support later means revisiting this ADR — an acceptable trade given
  no GPU is available to validate against today.

**Risk accepted**

Hand-written postprocessing is where subtle bugs live. Two were anticipated and
are pinned by tests: YOLOv8 has *no objectness row* (that was v5), and NMS must
be class-aware. A third was found by the tests during Phase 0 — see below.

## Notes

`np.clip(arr[:, [0, 2]], ..., out=arr[:, [0, 2]])` silently does nothing: fancy
indexing returns a *copy*, so `out=` writes to a discarded temporary. Strided
slicing (`arr[:, 0::2]`) returns a view and behaves correctly. Confusingly,
`arr[:, [0, 2]] -= x` on the adjacent line *is* correct, because augmented
assignment on a subscript calls `__setitem__`.

Caught by `test_clips_to_image_bounds` before any of it reached the API.
