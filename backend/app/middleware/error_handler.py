"""Global exception handling.

One place decides how an exception becomes an HTTP response. Routes raise
domain exceptions and never construct error responses, which keeps the wire
format uniform and makes it impossible for one endpoint to drift.

Information-disclosure rule enforced here: `DetectionError.context` is logged
server-side but never serialised into a response. Contexts carry filesystem
paths, model internals, and input shapes -- useful for an operator, a map of
the system for anyone else. Unexpected exceptions return a generic message with
the request ID attached, so a user can report the failure without the server
leaking a stack trace.
"""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging_config import get_logger
from app.models.schemas import ErrorResponse
from app.utils.exceptions import CapacityError, DetectionError, RateLimitError

logger = get_logger(__name__)


def _request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def _json_error(
    status_code: int,
    error_code: str,
    message: str,
    request_id: str | None,
    headers: dict[str, str] | None = None,
    details: dict[str, object] | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error_code=error_code,
        message=message,
        request_id=request_id,
        details=details,
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(exclude_none=True),
        headers=headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach all handlers. Called once from the app factory."""

    @app.exception_handler(DetectionError)
    async def handle_detection_error(
        request: Request, exc: DetectionError
    ) -> JSONResponse:
        """Domain errors. `context` is logged, never returned."""
        headers: dict[str, str] = {}
        if isinstance(exc, CapacityError | RateLimitError):
            headers["Retry-After"] = str(exc.retry_after_seconds)

        log = logger.bind(error_code=exc.error_code, path=request.url.path, **exc.context)
        if exc.http_status >= 500:
            log.error(exc.message)
        else:
            # 4xx is the client's problem, not an incident. Logging these at
            # error level trains operators to ignore the error level.
            log.warning(exc.message)

        return _json_error(
            status_code=exc.http_status,
            error_code=exc.error_code,
            message=exc.message,
            request_id=_request_id(request),
            headers=headers or None,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Pydantic/FastAPI schema failures.

        Field-level detail is safe and genuinely useful here -- it describes the
        client's own request, not server internals.
        """
        details = [
            {
                "field": ".".join(str(part) for part in error["loc"]),
                "message": error["msg"],
                "type": error["type"],
            }
            for error in exc.errors()
        ]
        logger.warning("request validation failed", path=request.url.path, errors=details)
        return _json_error(
            # Starlette renamed ENTITY -> CONTENT to match the current RFC. The
            # wire status is 422 either way; only the constant changed.
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="VALIDATION_FAILED",
            message="Request failed validation.",
            request_id=_request_id(request),
            details={"errors": details},
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        """404s and other framework-raised HTTP errors, in our envelope."""
        return _json_error(
            status_code=exc.status_code,
            error_code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
            request_id=_request_id(request),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        """Anything unanticipated.

        Full traceback to the logs; a generic message plus the request ID to the
        client. That pairing is what lets a user report a failure precisely
        without the server disclosing its internals.
        """
        logger.exception(
            "unhandled exception",
            path=request.url.path,
            method=request.method,
            exception_type=type(exc).__name__,
        )
        return _json_error(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="INTERNAL_ERROR",
            message="An internal error occurred. Quote the request_id when reporting.",
            request_id=_request_id(request),
        )
