"""Celery application.

Video processing is genuinely long-running -- a 60-second clip at 5-frame
sampling is ~360 inferences, roughly 30 seconds of CPU on this hardware. That
cannot live in a request handler: it would hold an HTTP connection open past
every sane proxy timeout, and it would consume the same bounded inference slots
that interactive image requests need.

So video runs out-of-band. The API accepts the upload, returns 202 with a task
id, and the client polls for progress.

The worker loads its OWN detector instance. Sharing one with the API process is
impossible anyway (separate processes), and keeping them separate means a
runaway video job cannot starve interactive requests.
"""

from __future__ import annotations

from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "detection",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # Results outlive the job so a client that polls late still gets an answer,
    # but not forever -- these are cached in Redis.
    result_expires=86_400,
    # One task at a time per worker. Video inference already saturates the CPU,
    # so a higher prefetch would just queue work inside a busy worker where the
    # API cannot see it.
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    # Hard ceiling. A pathological file must not occupy a worker indefinitely.
    task_time_limit=3600,
    task_soft_time_limit=3300,
    broker_connection_retry_on_startup=True,
)
