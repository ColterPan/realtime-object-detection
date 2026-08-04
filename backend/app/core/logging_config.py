"""Structured logging.

JSON to stdout, one object per line. That is deliberately the whole story: any
collector (Docker, Loki, CloudWatch, an ELK shipper) can ingest it without the
application knowing anything about the destination. No log files, no rotation,
no shipper library as a dependency.

Every line inside a request automatically carries `request_id`, propagated via
`contextvars` rather than threaded through function signatures. contextvars are
the only mechanism that survives both `await` boundaries and
`run_in_executor` hops, which matters here because inference runs in a thread
pool while the request stays on the event loop.
"""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar
from typing import Any

import structlog
from structlog.types import EventDict, Processor

# Bound by RequestIDMiddleware; read by the processor below.
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


def add_request_id(_logger: Any, _method: str, event_dict: EventDict) -> EventDict:
    """Attach the current request's ID to every log line."""
    request_id = request_id_var.get()
    if request_id is not None:
        event_dict["request_id"] = request_id
    return event_dict


def add_service_name(_logger: Any, _method: str, event_dict: EventDict) -> EventDict:
    event_dict["service"] = "detection-api"
    return event_dict


def drop_color_message(_logger: Any, _method: str, event_dict: EventDict) -> EventDict:
    """Remove uvicorn's duplicate pre-coloured copy of the message."""
    event_dict.pop("color_message", None)
    return event_dict


def configure_logging(level: str = "INFO", log_format: str = "json") -> None:
    """Initialise structlog and route stdlib logging through it.

    Third-party libraries (uvicorn, sqlalchemy, celery) use stdlib `logging`.
    Without the ProcessorFormatter bridge their output would stay unstructured
    plain text while ours was JSON -- two formats interleaved in one stream,
    which defeats machine parsing.
    """
    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)

    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        add_service_name,
        add_request_id,
        drop_color_message,
        timestamper,
        structlog.processors.StackInfoRenderer(),
    ]

    structlog.configure(
        processors=[
            *shared_processors,
            # Hands off to ProcessorFormatter, which does the final rendering.
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    if log_format == "json":
        renderer: Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    formatter = structlog.stdlib.ProcessorFormatter(
        # format_exc_info only runs for stdlib records; structlog's own path
        # already handled exceptions upstream.
        foreign_pre_chain=[*shared_processors, structlog.processors.format_exc_info],
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    # Replace rather than append: uvicorn installs its own handlers, and leaving
    # them attached double-logs every line.
    root_logger.handlers = [handler]
    root_logger.setLevel(level)

    for noisy in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(noisy).handlers = []
        logging.getLogger(noisy).propagate = True

    # SQLAlchemy logs every statement at INFO when echo is on. Too loud for
    # normal operation; raise the floor.
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Module-level logger. Use `get_logger(__name__)`."""
    return structlog.stdlib.get_logger(name)
