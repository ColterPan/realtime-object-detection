#!/usr/bin/env python
"""Export Ultralytics YOLOv8 weights to ONNX.

This is the ONLY module permitted to import `ultralytics`. It runs on a dev
machine or in CI, never in the runtime image -- `ultralytics` drags in torch
(~2.5GB), and keeping it out is what holds the runtime image near 500MB.

The exported .onnx is consumed by BOTH the Python backend and the browser
(onnxruntime-web), which is what makes the parity test meaningful.

LICENSING: YOLOv8 weights are AGPL-3.0. Exporting to ONNX does not change that.
See the licensing section in README.md.

Usage:
    python scripts/export_model.py                    # yolov8n, 640px
    python scripts/export_model.py --models n s m     # several variants
    python scripts/export_model.py --imgsz 480        # smaller input
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
logger = logging.getLogger("export")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models"

# opset 12 is chosen for onnxruntime-web compatibility: the WASM backend lags the
# native runtime on newer opsets, and the browser is the constraining consumer.
ONNX_OPSET = 12


def export_variant(
    variant: str, imgsz: int, output_dir: Path, opset: int = ONNX_OPSET
) -> Path:
    """Export one yolov8 variant. Returns the path to the .onnx file."""
    # Imported lazily so `--help` works without torch installed.
    from ultralytics import YOLO

    model_name = f"yolov8{variant}"
    logger.info("exporting %s at %dpx (opset %d)", model_name, imgsz, opset)

    # Downloads the .pt on first run if absent.
    model = YOLO(f"{model_name}.pt")

    # dynamic=False bakes a fixed 1x3xHxW input shape. Static shapes let ORT
    # pre-plan memory and are measurably faster; we never batch on CPU anyway,
    # since a single image already saturates every core.
    exported = model.export(format="onnx", imgsz=imgsz, opset=opset, dynamic=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{model_name}.onnx"

    exported_path = Path(exported)
    if exported_path.resolve() != destination.resolve():
        shutil.move(str(exported_path), destination)

    size_mb = destination.stat().st_size / (1024 * 1024)
    logger.info("wrote %s (%.1f MB)", destination, size_mb)
    return destination


def verify_export(onnx_path: Path, imgsz: int) -> None:
    """Load the export in the *runtime* stack and assert its shape contract.

    Exporting with ultralytics and serving with onnxruntime are different code
    paths; verifying here means a broken export fails at build time rather than
    at the first request.
    """
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    logger.info("  input : %s %s", model_input.name, model_input.shape)

    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    outputs = session.run(None, {model_input.name: dummy})
    shape = outputs[0].shape
    logger.info("  output: %s", shape)

    if len(shape) != 3 or shape[1] < 5:
        raise SystemExit(
            f"unexpected output shape {shape}; expected (1, 4+num_classes, anchors)"
        )

    num_classes = shape[1] - 4
    logger.info("  classes: %d", num_classes)

    metadata = session.get_modelmeta().custom_metadata_map
    if "names" not in metadata:
        logger.warning("  no 'names' in metadata; detector will fall back to COCO")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["n"],
        choices=["n", "s", "m", "l", "x"],
        help="variants to export (default: n, the only one meeting the CPU SLO)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="input size (def: 640)")
    parser.add_argument("--opset", type=int, default=ONNX_OPSET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    try:
        import ultralytics  # noqa: F401
    except ImportError:
        logger.error(
            "ultralytics is not installed. It is a dev-only dependency:\n"
            "    pip install -r requirements-dev.txt"
        )
        return 1

    for variant in args.models:
        try:
            path = export_variant(variant, args.imgsz, args.output_dir, args.opset)
            verify_export(path, args.imgsz)
        except Exception:
            logger.exception("export failed for yolov8%s", variant)
            return 1

    logger.info("done -- %d model(s) in %s", len(args.models), args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
