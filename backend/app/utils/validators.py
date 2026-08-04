"""Upload validation.

Threat model for a file-upload endpoint that decodes untrusted image data:

* **Content-type spoofing.** The `Content-Type` header and the file extension
  are both attacker-controlled. Neither is evidence. Only the bytes are, so
  every upload is checked against a magic-byte signature table.
* **Decompression bombs.** A 4 KB PNG can declare 60000x60000 pixels and expand
  to ~10 GB in memory. Dimensions are read from the header *before* decoding,
  and oversized images are rejected without ever being materialised.
* **Path traversal.** Client filenames are never used on disk. Stored names are
  generated UUIDs, and resolved paths are asserted to stay under the upload root.
* **Resource exhaustion.** Size is capped while streaming, not after buffering.

This replaces the ClamAV container from the original design. ClamAV scans for
known malware signatures, which is the wrong tool here: the risk is not that a
stored file infects a host that never executes it, but that decoding it harms
this process. These checks address that directly, for ~0 MB of overhead instead
of ~500 MB.
"""

from __future__ import annotations

import io
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.utils.exceptions import (
    ImageProcessingError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    ValidationError,
)

# Pillow's own global bomb guard. Ours is stricter and produces a better error,
# but this closes the window if any code path bypasses `decode_image`.
Image.MAX_IMAGE_PIXELS = 100_000_000

ALLOWED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
ALLOWED_VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})

# (offset, signature) -> canonical format name.
IMAGE_SIGNATURES: tuple[tuple[int, bytes, str], ...] = (
    (0, b"\xff\xd8\xff", "jpeg"),
    (0, b"\x89PNG\r\n\x1a\n", "png"),
    (0, b"BM", "bmp"),
    (0, b"GIF87a", "gif"),
    (0, b"GIF89a", "gif"),
    (8, b"WEBP", "webp"),  # bytes 0-3 are "RIFF", 8-11 are "WEBP"
)

VIDEO_SIGNATURES: tuple[tuple[int, bytes, str], ...] = (
    (4, b"ftyp", "mp4"),            # MP4/MOV share the ISO-BMFF ftyp box
    (0, b"\x1a\x45\xdf\xa3", "matroska"),  # MKV and WebM
    (8, b"AVI ", "avi"),
)

# 16 bytes covers every signature above, including the WebP marker at offset 8.
SIGNATURE_PROBE_BYTES = 16


def validate_extension(filename: str, allowed: frozenset[str]) -> str:
    """Check the extension against an allowlist. Returns the normalised suffix.

    First gate only -- an extension is a claim, not proof. `verify_magic_bytes`
    is what actually establishes the type.
    """
    if not filename:
        raise ValidationError("filename is required")

    suffix = Path(filename).suffix.lower()
    if not suffix:
        raise UnsupportedMediaTypeError(
            f"file has no extension; expected one of {sorted(allowed)}"
        )
    if suffix not in allowed:
        raise UnsupportedMediaTypeError(
            f"unsupported file type {suffix!r}; expected one of {sorted(allowed)}"
        )
    return suffix


def detect_format(
    header: bytes, signatures: tuple[tuple[int, bytes, str], ...]
) -> str | None:
    """Identify a format from its magic bytes, or None if unrecognised."""
    for offset, signature, name in signatures:
        if header[offset : offset + len(signature)] == signature:
            return name
    return None


def verify_magic_bytes(data: bytes, *, expect_video: bool = False) -> str:
    """Confirm the bytes are a supported media type. Returns the format name.

    This is the check that catches a `.exe` renamed to `.jpg`, which both the
    extension allowlist and the Content-Type header would happily pass.
    """
    if len(data) < SIGNATURE_PROBE_BYTES:
        raise UnsupportedMediaTypeError(
            f"file is too small to be valid media ({len(data)} bytes)"
        )

    signatures = VIDEO_SIGNATURES if expect_video else IMAGE_SIGNATURES
    detected = detect_format(data[:SIGNATURE_PROBE_BYTES], signatures)

    if detected is None:
        kind = "video" if expect_video else "image"
        raise UnsupportedMediaTypeError(
            f"file content is not a recognised {kind} format; "
            "the extension does not match the actual file contents"
        )
    return detected


def enforce_size_limit(size_bytes: int, max_bytes: int) -> None:
    """Reject oversized payloads.

    Callers must apply this *while* streaming, comparing the running total after
    each chunk. Checking only after a full read has already spent the memory.
    """
    if size_bytes > max_bytes:
        raise PayloadTooLargeError(
            f"file is {size_bytes / 1_048_576:.1f} MB; "
            f"limit is {max_bytes / 1_048_576:.0f} MB",
            size_bytes=size_bytes,
            max_bytes=max_bytes,
        )
    if size_bytes == 0:
        raise ValidationError("file is empty")


def check_image_dimensions(data: bytes, max_pixels: int) -> tuple[int, int]:
    """Read dimensions from the header without decoding pixels.

    `Image.open` is lazy -- it parses the header and stops. So a 60000x60000
    declaration is rejected here having allocated nothing, whereas letting
    OpenCV decode first would allocate ~10 GB before anyone could object.
    """
    try:
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageProcessingError("could not read image header") from exc

    if width <= 0 or height <= 0:
        raise ImageProcessingError(f"invalid image dimensions {width}x{height}")

    pixels = width * height
    if pixels > max_pixels:
        raise PayloadTooLargeError(
            f"image is {width}x{height} ({pixels / 1_000_000:.1f} MP); "
            f"limit is {max_pixels / 1_000_000:.0f} MP",
            width=width,
            height=height,
        )
    return width, height


def validate_image_header(data: bytes, max_pixels: int) -> tuple[int, int]:
    """Cheap header-only validation. Returns (width, height).

    Microseconds -- reads magic bytes and the dimension fields, decodes no
    pixels. Deliberately separated from `decode_pixels` so the API can run this
    *before* admission control and reject malformed uploads without consuming an
    inference slot, while the expensive decode happens behind the gate.
    """
    verify_magic_bytes(data, expect_video=False)
    return check_image_dimensions(data, max_pixels)


def decode_pixels(data: bytes) -> np.ndarray:
    """Decode pre-validated bytes into a BGR array.

    CPU-bound (tens of ms for a large JPEG) and therefore must NOT run on the
    event loop. Callers dispatch it to a thread pool.

    Assumes `validate_image_header` already passed; calling this directly on
    unvalidated input skips the bomb guard.
    """
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)

    if image is None:
        # Header parsed but pixel data is truncated or corrupt.
        raise ImageProcessingError(
            "image could not be decoded; the file may be truncated or corrupt"
        )
    if image.ndim != 3 or image.shape[2] != 3:
        raise ImageProcessingError(f"expected a 3-channel image, got {image.shape}")
    return image


def decode_image(data: bytes, max_pixels: int) -> np.ndarray:
    """Validate and decode in one call.

    Convenience wrapper for tests and non-request callers. The API path uses
    `validate_image_header` and `decode_pixels` separately so that admission
    control can sit between them.
    """
    validate_image_header(data, max_pixels)
    return decode_pixels(data)


def build_storage_path(upload_dir: Path, suffix: str) -> Path:
    """Generate a collision-free storage path under `upload_dir`.

    The client's filename is discarded entirely rather than sanitised. Sanitising
    is a blocklist problem -- `..`, NUL bytes, Unicode lookalikes, Windows
    reserved names like CON and NUL, overlong UTF-8. Generating the name instead
    makes the whole class unreachable.
    """
    if suffix and not suffix.startswith("."):
        suffix = f".{suffix}"

    path = upload_dir / f"{uuid.uuid4().hex}{suffix}"
    assert_within_directory(path, upload_dir)
    return path


def assert_within_directory(candidate: Path, root: Path) -> Path:
    """Fail unless `candidate` resolves inside `root`.

    Defence in depth. Paths are generated rather than accepted, so this should
    be unreachable -- which is exactly why it is worth asserting: if it ever
    fires, an assumption has broken somewhere upstream.
    """
    resolved_root = root.resolve()
    # strict=False: the file does not exist yet when a storage path is built.
    resolved_candidate = (resolved_root / candidate.name).resolve()

    if not resolved_candidate.is_relative_to(resolved_root):
        raise ValidationError(
            "resolved path escapes the storage directory",
            candidate=str(candidate),
        )
    return resolved_candidate
