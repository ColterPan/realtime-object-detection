"""Prometheus metrics.

Chosen deliberately over the spec's longer list. Each metric here answers a
question someone would actually ask during an incident:

  * Is it up, and is it serving errors?        -> http_requests_total
  * Is it slow, and at which stage?            -> inference_duration_seconds
  * Is it shedding load?                       -> inference_rejected_total
  * Is it saturated right now?                 -> inference_in_flight
  * Is the cache doing anything?               -> cache_operations_total

Metrics not collected, and why: GPU memory (there is no GPU -- see ADR-0001),
and per-class detection counters (80 COCO classes x labels is a cardinality
trap that buys a dashboard nobody uses; that question is answered by the
statistics endpoint, backed by Postgres, where it belongs).

Histogram buckets are chosen around the MEASURED p50/p95 (81ms / 125ms) rather
than the library defaults, which cluster below 100ms and above 1s and would put
almost every observation in one bucket -- making the histogram useless for the
one thing it exists for.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

# A private registry, not the global default. The default registry is process
# global and picks up anything any imported library decides to register, which
# makes test isolation impossible.
REGISTRY = CollectorRegistry()

# Buckets straddling the measured p50 (81ms) and p95 (125ms), with headroom to
# catch a regression rather than saturating the top bucket.
LATENCY_BUCKETS = (0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.5, 5.0)

http_requests_total = Counter(
    "http_requests_total",
    "HTTP requests by method, path template, and status.",
    # The PATH TEMPLATE, never the raw path: labelling with /detections/{uuid}
    # expanded would create one time series per detection id and eventually
    # take Prometheus down.
    ["method", "path", "status"],
    registry=REGISTRY,
)

http_request_duration_seconds = Histogram(
    "http_request_duration_seconds",
    "End-to-end HTTP request latency.",
    ["method", "path"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)

inference_duration_seconds = Histogram(
    "inference_duration_seconds",
    "Model inference latency by pipeline stage.",
    # Stage-labelled because the stages have different remedies: inference is
    # 'use a smaller model', queue_wait is 'add capacity'.
    ["model", "stage"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)

inference_total = Counter(
    "inference_total",
    "Completed inferences.",
    ["model"],
    registry=REGISTRY,
)

inference_rejected_total = Counter(
    "inference_rejected_total",
    "Requests shed by admission control (503). Expected under load, not a fault.",
    ["model"],
    registry=REGISTRY,
)

inference_in_flight = Gauge(
    "inference_in_flight",
    "Inferences currently executing.",
    registry=REGISTRY,
)

inference_capacity = Gauge(
    "inference_capacity",
    "Maximum concurrent inferences (the semaphore limit).",
    registry=REGISTRY,
)

objects_detected_total = Counter(
    "objects_detected_total",
    "Objects detected across all requests.",
    ["model"],
    registry=REGISTRY,
)

cache_operations_total = Counter(
    "cache_operations_total",
    "Cache outcomes: hit, miss, or error.",
    ["result"],
    registry=REGISTRY,
)

model_load_duration_seconds = Gauge(
    "model_load_duration_seconds",
    "Time taken to load the model at startup.",
    ["model"],
    registry=REGISTRY,
)

video_tasks_total = Counter(
    "video_tasks_total",
    "Video processing tasks by outcome.",
    ["outcome"],
    registry=REGISTRY,
)


def observe_inference(
    model: str,
    preprocess_s: float,
    inference_s: float,
    postprocess_s: float,
    queue_wait_s: float,
    object_count: int,
) -> None:
    """Record one completed inference across every relevant metric."""
    inference_duration_seconds.labels(model, "preprocess").observe(preprocess_s)
    inference_duration_seconds.labels(model, "inference").observe(inference_s)
    inference_duration_seconds.labels(model, "postprocess").observe(postprocess_s)
    inference_duration_seconds.labels(model, "queue_wait").observe(queue_wait_s)
    inference_total.labels(model).inc()
    objects_detected_total.labels(model).inc(object_count)
