#!/usr/bin/env python
"""Measure real inference latency and memory on THIS machine.

This is the Phase 0 gate. The performance numbers in README.md come from here,
not from a vendor benchmark or an estimate. If the measured p95 misses the
target, the target gets rewritten -- the measurement does not.

Methodology notes that make the numbers trustworthy:
  * Warmup iterations are discarded. The first few runs include lazy arena
    allocation and cache warming, and are 2-10x slower than steady state.
  * preprocess / inference / postprocess are timed separately, because only
    postprocess varies with image content.
  * Latency is reported as percentiles, not a mean. A mean hides the tail, and
    the tail is what a p95 SLO is about.
  * On a 15W laptop CPU, sustained throughput is lower than burst -- thermal
    throttling is real. `--duration-mode` measures the sustained case.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --image path/to/photo.jpg --iterations 200
    python scripts/benchmark.py --duration-mode 60     # sustained/thermal check
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.detector import OnnxYoloDetector
from app.utils.exceptions import ModelLoadError

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("benchmark")


def make_synthetic_image(width: int = 1280, height: int = 720) -> np.ndarray:
    """Build a structured scene when no real image is supplied.

    Deliberately not pure noise: noise yields near-zero detections, which makes
    postprocess timing unrealistically fast. Shapes produce some candidate boxes.

    Latency for pre+inference is content-independent anyway -- YOLO's graph is
    fixed-cost regardless of what is in the frame. Only postprocess (NMS) scales
    with the number of surviving boxes. Use --image for a fully realistic figure.
    """
    rng = np.random.default_rng(seed=42)
    image = np.full((height, width, 3), 120, dtype=np.uint8)

    # Gradient sky + ground plane.
    for y in range(height // 2):
        image[y, :] = (200 - y // 4, 180 - y // 5, 150 - y // 6)

    for _ in range(12):
        x1 = int(rng.integers(0, width - 200))
        y1 = int(rng.integers(height // 3, height - 150))
        w = int(rng.integers(60, 200))
        h = int(rng.integers(80, 150))
        color = tuple(int(c) for c in rng.integers(0, 255, size=3))
        cv2.rectangle(image, (x1, y1), (x1 + w, y1 + h), color, -1)
        cv2.circle(image, (x1 + w // 2, y1 - 20), 25, (200, 170, 150), -1)

    noise = rng.normal(0, 8, image.shape).astype(np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. No interpolation -- every reported number is one
    that was actually observed."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int(len(ordered) * pct / 100.0), len(ordered) - 1)
    return ordered[index]


def get_rss_mb() -> float | None:
    """Process resident memory, or None if psutil is unavailable."""
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / (1024 * 1024)


def summarize(name: str, samples: list[float]) -> dict[str, float]:
    return {
        "stage": name,
        "mean_ms": round(statistics.fmean(samples), 2),
        "stdev_ms": round(statistics.pstdev(samples), 2) if len(samples) > 1 else 0.0,
        "min_ms": round(min(samples), 2),
        "p50_ms": round(percentile(samples, 50), 2),
        "p90_ms": round(percentile(samples, 90), 2),
        "p95_ms": round(percentile(samples, 95), 2),
        "p99_ms": round(percentile(samples, 99), 2),
        "max_ms": round(max(samples), 2),
    }


def run_benchmark(
    detector: OnnxYoloDetector,
    image: np.ndarray,
    iterations: int,
    warmup: int,
    confidence: float,
) -> dict[str, object]:
    logger.info("  warmup: %d iterations (discarded)", warmup)
    for _ in range(warmup):
        detector.detect(image, confidence_threshold=confidence)

    rss_before = get_rss_mb()
    pre: list[float] = []
    inf: list[float] = []
    post: list[float] = []
    total: list[float] = []
    detection_counts: list[int] = []

    logger.info("  measuring: %d iterations", iterations)
    wall_start = time.perf_counter()
    for i in range(iterations):
        result = detector.detect(image, confidence_threshold=confidence)
        pre.append(result.preprocess_ms)
        inf.append(result.inference_ms)
        post.append(result.postprocess_ms)
        total.append(result.total_ms)
        detection_counts.append(len(result.detections))
        if iterations >= 20 and (i + 1) % (iterations // 5) == 0:
            logger.info("    %d/%d", i + 1, iterations)
    wall_elapsed = time.perf_counter() - wall_start
    rss_after = get_rss_mb()

    return {
        "iterations": iterations,
        "warmup": warmup,
        "stages": [
            summarize("preprocess", pre),
            summarize("inference", inf),
            summarize("postprocess", post),
            summarize("total", total),
        ],
        "throughput_fps": round(iterations / wall_elapsed, 2),
        "wall_seconds": round(wall_elapsed, 2),
        "mean_detections": round(statistics.fmean(detection_counts), 1),
        "rss_mb_before": round(rss_before, 1) if rss_before else None,
        "rss_mb_after": round(rss_after, 1) if rss_after else None,
    }


def run_sustained(
    detector: OnnxYoloDetector, image: np.ndarray, seconds: int, confidence: float
) -> dict[str, object]:
    """Run continuously to expose thermal throttling on laptop CPUs.

    Compares the first and last 10% of samples. A large gap means the chip is
    downclocking and burst benchmarks are overstating real sustained capacity.
    """
    logger.info("  sustained load: %ds", seconds)
    samples: list[float] = []
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        samples.append(detector.detect(image, confidence_threshold=confidence).total_ms)

    bucket = max(1, len(samples) // 10)
    first, last = samples[:bucket], samples[-bucket:]
    first_mean = statistics.fmean(first)
    last_mean = statistics.fmean(last)
    return {
        "duration_seconds": seconds,
        "samples": len(samples),
        "first_decile_mean_ms": round(first_mean, 2),
        "last_decile_mean_ms": round(last_mean, 2),
        "throttle_pct": round((last_mean - first_mean) / first_mean * 100, 1),
        "sustained_fps": round(len(samples) / seconds, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["yolov8n"])
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--image", type=Path, help="real image (recommended)")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=4, help="ORT intra-op threads")
    parser.add_argument(
        "--duration-mode",
        type=int,
        metavar="SECONDS",
        help="also run a sustained-load thermal check",
    )
    parser.add_argument("--output", type=Path, help="write JSON results here")
    args = parser.parse_args()

    if args.image:
        if not args.image.is_file():
            logger.error("image not found: %s", args.image)
            return 1
        image = cv2.imread(str(args.image))
        if image is None:
            logger.error("could not decode image: %s", args.image)
            return 1
        source = str(args.image)
    else:
        image = make_synthetic_image()
        source = "synthetic 1280x720"
        logger.warning(
            "no --image given; using a synthetic scene. "
            "Latency is content-independent except for postprocess."
        )

    logger.info("=" * 68)
    logger.info("BENCHMARK  %s", datetime.now(UTC).isoformat(timespec="seconds"))
    logger.info("=" * 68)
    logger.info("machine : %s %s", platform.system(), platform.machine())
    logger.info("cpu     : %s", platform.processor() or "unknown")
    logger.info("python  : %s", platform.python_version())
    logger.info("image   : %s (%dx%d)", source, image.shape[1], image.shape[0])
    logger.info("threads : %d intra-op", args.threads)
    logger.info("")

    results: dict[str, object] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "config": {
            "image_source": source,
            "image_width": int(image.shape[1]),
            "image_height": int(image.shape[0]),
            "iterations": args.iterations,
            "warmup": args.warmup,
            "confidence_threshold": args.confidence,
            "intra_op_threads": args.threads,
        },
        "models": {},
    }

    for model_name in args.models:
        model_path = args.model_dir / f"{model_name}.onnx"
        logger.info("-" * 68)
        logger.info("%s", model_name)
        logger.info("-" * 68)
        try:
            detector = OnnxYoloDetector(
                model_path=model_path,
                name=model_name,
                intra_op_threads=args.threads,
            )
        except ModelLoadError as exc:
            logger.error("  skipped: %s", exc.message)
            logger.error(
                "  hint: python scripts/export_model.py --models %s",
                model_name.replace("yolov8", ""),
            )
            continue

        logger.info("  load time: %.0f ms", detector.load_time_ms)
        model_result = run_benchmark(
            detector, image, args.iterations, args.warmup, args.confidence
        )
        model_result["load_time_ms"] = round(detector.load_time_ms, 1)
        model_result["model_size_mb"] = round(
            model_path.stat().st_size / (1024 * 1024), 1
        )

        if args.duration_mode:
            model_result["sustained"] = run_sustained(
                detector, image, args.duration_mode, args.confidence
            )

        results["models"][model_name] = model_result  # type: ignore[index]

        logger.info("")
        logger.info("  %-13s %8s %8s %8s %8s", "stage", "p50", "p90", "p95", "p99")
        for stage in model_result["stages"]:  # type: ignore[index]
            logger.info(
                "  %-13s %7.1fms %7.1fms %7.1fms %7.1fms",
                stage["stage"],
                stage["p50_ms"],
                stage["p90_ms"],
                stage["p95_ms"],
                stage["p99_ms"],
            )
        logger.info("")
        logger.info("  throughput   : %.1f FPS", model_result["throughput_fps"])
        logger.info("  detections   : %.1f avg", model_result["mean_detections"])
        if model_result["rss_mb_after"]:
            logger.info("  process RSS  : %.0f MB", model_result["rss_mb_after"])
        if args.duration_mode:
            s = model_result["sustained"]  # type: ignore[index]
            logger.info(
                "  sustained    : %.1f FPS (%+.1f%% drift over %ds)",
                s["sustained_fps"],
                s["throttle_pct"],
                s["duration_seconds"],
            )
        logger.info("")

    if not results["models"]:  # type: ignore[truthy-bool]
        logger.error("no models benchmarked")
        return 1

    output_path = args.output or (
        BACKEND_ROOT
        / "scripts"
        / f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("results written to %s", output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
