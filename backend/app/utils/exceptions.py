"""Custom exception hierarchy.

Every exception carries an `error_code` (stable, machine-readable, safe to log
and to return to clients) and an `http_status`. The global handler in
`app/middleware/error_handler.py` maps these to responses, so route code raises
domain exceptions and never builds error responses by hand.

`message` is client-safe. Anything sensitive belongs in `context`, which is
logged server-side and never serialised into a response body.
"""

from __future__ import annotations

from typing import Any


class DetectionError(Exception):
    """Base class for all application errors."""

    error_code: str = "INTERNAL_ERROR"
    http_status: int = 500

    def __init__(self, message: str, **context: Any) -> None:
        super().__init__(message)
        self.message = message
        self.context = context

    def to_dict(self) -> dict[str, Any]:
        """Client-safe representation. Deliberately excludes `context`."""
        return {"error_code": self.error_code, "message": self.message}


class ModelLoadError(DetectionError):
    """Model file missing, corrupt, or incompatible with this runtime."""

    error_code = "MODEL_LOAD_FAILED"
    http_status = 503


class InferenceError(DetectionError):
    """The model ran but failed or returned something unusable."""

    error_code = "INFERENCE_FAILED"
    http_status = 500


class ImageProcessingError(DetectionError):
    """Decoding or transforming image/video data failed."""

    error_code = "IMAGE_PROCESSING_FAILED"
    http_status = 400


class ValidationError(DetectionError):
    """Input failed a business or security rule beyond schema validation."""

    error_code = "VALIDATION_FAILED"
    http_status = 400


class PayloadTooLargeError(ValidationError):
    """Upload exceeded the configured byte cap."""

    error_code = "PAYLOAD_TOO_LARGE"
    http_status = 413


class UnsupportedMediaTypeError(ValidationError):
    """Extension or magic bytes are not in the allowlist."""

    error_code = "UNSUPPORTED_MEDIA_TYPE"
    http_status = 415


class CapacityError(DetectionError):
    """Inference admission control rejected the request.

    Not a failure: this is backpressure working as designed. The handler adds a
    `Retry-After` header. See docs/adr/0002-bounded-concurrency.md.
    """

    error_code = "CAPACITY_EXCEEDED"
    http_status = 503

    def __init__(
        self, message: str, retry_after_seconds: int = 5, **context: Any
    ) -> None:
        super().__init__(message, **context)
        self.retry_after_seconds = retry_after_seconds


class RateLimitError(DetectionError):
    """Client exceeded its request quota for the current window."""

    error_code = "RATE_LIMIT_EXCEEDED"
    http_status = 429

    def __init__(
        self, message: str, retry_after_seconds: int = 60, **context: Any
    ) -> None:
        super().__init__(message, **context)
        self.retry_after_seconds = retry_after_seconds


class InferenceTimeoutError(DetectionError):
    """Inference exceeded its wall-clock budget."""

    error_code = "INFERENCE_TIMEOUT"
    http_status = 504


class ResourceNotFoundError(DetectionError):
    """Requested detection, model, or artifact does not exist."""

    error_code = "NOT_FOUND"
    http_status = 404


class DatabaseError(DetectionError):
    """Database operation failed."""

    error_code = "DATABASE_ERROR"
    http_status = 500


class CacheError(DetectionError):
    """Cache backend failed.

    Callers should treat this as non-fatal and fall through to the source: a
    dead cache must degrade performance, never availability.
    """

    error_code = "CACHE_ERROR"
    http_status = 500
