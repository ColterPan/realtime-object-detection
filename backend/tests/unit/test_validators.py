"""Unit tests for upload validation.

These are security controls, so the tests are written from an attacker's point
of view: what would someone send to get arbitrary bytes decoded, exhaust memory,
or write outside the upload directory?
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from app.utils.exceptions import (
    ImageProcessingError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    ValidationError,
)
from app.utils.validators import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    build_storage_path,
    check_image_dimensions,
    decode_image,
    decode_pixels,
    detect_format,
    enforce_size_limit,
    validate_extension,
    validate_image_header,
    verify_magic_bytes,
)


def make_jpeg(width: int = 64, height: int = 64) -> bytes:
    image = np.full((height, width, 3), 128, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return bytes(buffer)


def make_png(width: int = 64, height: int = 64) -> bytes:
    image = np.full((height, width, 3), 200, dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return bytes(buffer)


class TestValidateExtension:
    @pytest.mark.parametrize(
        "filename", ["photo.jpg", "PHOTO.JPG", "a.jpeg", "x.png", "y.BMP", "z.webp"]
    )
    def test_accepts_allowed_extensions_case_insensitively(self, filename: str) -> None:
        assert validate_extension(filename, ALLOWED_IMAGE_EXTENSIONS).startswith(".")

    @pytest.mark.parametrize("filename", ["a.txt", "b.exe", "c.svg", "d.pdf", "e.gif"])
    def test_rejects_disallowed_extensions(self, filename: str) -> None:
        with pytest.raises(UnsupportedMediaTypeError):
            validate_extension(filename, ALLOWED_IMAGE_EXTENSIONS)

    def test_rejects_missing_extension(self) -> None:
        with pytest.raises(UnsupportedMediaTypeError, match="no extension"):
            validate_extension("noextension", ALLOWED_IMAGE_EXTENSIONS)

    def test_rejects_empty_filename(self) -> None:
        with pytest.raises(ValidationError, match="filename is required"):
            validate_extension("", ALLOWED_IMAGE_EXTENSIONS)

    def test_uses_only_the_final_extension(self) -> None:
        """`evil.jpg.exe` must be judged on `.exe`, not the decoy `.jpg`."""
        with pytest.raises(UnsupportedMediaTypeError):
            validate_extension("evil.jpg.exe", ALLOWED_IMAGE_EXTENSIONS)

    def test_video_allowlist_is_separate_from_images(self) -> None:
        assert validate_extension("clip.mp4", ALLOWED_VIDEO_EXTENSIONS) == ".mp4"
        with pytest.raises(UnsupportedMediaTypeError):
            validate_extension("clip.mp4", ALLOWED_IMAGE_EXTENSIONS)


class TestMagicBytes:
    def test_accepts_real_jpeg(self) -> None:
        assert verify_magic_bytes(make_jpeg()) == "jpeg"

    def test_accepts_real_png(self) -> None:
        assert verify_magic_bytes(make_png()) == "png"

    def test_rejects_windows_executable_renamed_as_image(self) -> None:
        """The core check: extension and Content-Type are both attacker-supplied."""
        pe_header = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00rest"
        with pytest.raises(UnsupportedMediaTypeError, match="not a recognised"):
            verify_magic_bytes(pe_header)

    def test_rejects_elf_binary(self) -> None:
        elf = b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00payload"
        with pytest.raises(UnsupportedMediaTypeError):
            verify_magic_bytes(elf)

    def test_rejects_shell_script(self) -> None:
        with pytest.raises(UnsupportedMediaTypeError):
            verify_magic_bytes(b"#!/bin/sh\nrm -rf /\n# padding to reach 16 bytes")

    def test_rejects_svg_which_can_carry_script(self) -> None:
        svg = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
        with pytest.raises(UnsupportedMediaTypeError):
            verify_magic_bytes(svg)

    def test_rejects_file_too_short_to_have_a_signature(self) -> None:
        with pytest.raises(UnsupportedMediaTypeError, match="too small"):
            verify_magic_bytes(b"\xff\xd8\xff")

    def test_jpeg_is_not_accepted_when_a_video_is_expected(self) -> None:
        with pytest.raises(UnsupportedMediaTypeError, match="video"):
            verify_magic_bytes(make_jpeg(), expect_video=True)

    def test_detect_format_returns_none_for_unknown(self) -> None:
        from app.utils.validators import IMAGE_SIGNATURES

        assert detect_format(b"UNKNOWNDATA12345", IMAGE_SIGNATURES) is None

    def test_webp_signature_is_read_at_the_correct_offset(self) -> None:
        """WEBP sits at byte 8, after the RIFF header. An offset bug silently
        rejects every WebP upload."""
        from app.utils.validators import IMAGE_SIGNATURES

        riff_webp = b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP" + b"VP8 "
        assert detect_format(riff_webp, IMAGE_SIGNATURES) == "webp"


class TestSizeLimit:
    def test_accepts_within_limit(self) -> None:
        enforce_size_limit(500, 1000)

    def test_accepts_exactly_at_limit(self) -> None:
        enforce_size_limit(1000, 1000)

    def test_rejects_over_limit(self) -> None:
        with pytest.raises(PayloadTooLargeError):
            enforce_size_limit(1001, 1000)

    def test_rejects_empty_file(self) -> None:
        with pytest.raises(ValidationError, match="empty"):
            enforce_size_limit(0, 1000)

    def test_error_message_reports_megabytes(self) -> None:
        with pytest.raises(PayloadTooLargeError, match="MB"):
            enforce_size_limit(600 * 1_048_576, 500 * 1_048_576)


class TestDecompressionBombGuard:
    def test_accepts_normal_dimensions(self) -> None:
        assert check_image_dimensions(make_jpeg(640, 480), max_pixels=50_000_000) == (
            640,
            480,
        )

    def test_rejects_image_exceeding_the_pixel_budget(self) -> None:
        with pytest.raises(PayloadTooLargeError, match="MP"):
            check_image_dimensions(make_jpeg(2000, 2000), max_pixels=1_000_000)

    # PIL's own global guard also fires on this fixture (144MP > its 100MP
    # limit). That is defence in depth working; the warning is expected here.
    @pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")
    def test_rejects_a_decompression_bomb_without_decoding_it(self) -> None:
        """A tiny PNG declaring an enormous canvas.

        A solid 12000x12000 PNG is a few KB on disk but ~432 MB decoded. This
        must be rejected from the header alone -- if it were decoded first, the
        allocation has already happened and the guard is pointless.
        """
        buffer = io.BytesIO()
        Image.new("RGB", (12000, 12000), color=(255, 0, 0)).save(
            buffer, format="PNG", optimize=True
        )
        bomb = buffer.getvalue()

        assert len(bomb) < 500_000, "fixture should be small on disk"
        with pytest.raises(PayloadTooLargeError):
            check_image_dimensions(bomb, max_pixels=50_000_000)

    def test_rejects_unreadable_header(self) -> None:
        with pytest.raises(ImageProcessingError, match="header"):
            check_image_dimensions(b"\xff\xd8\xff" + b"\x00" * 100, max_pixels=1_000_000)


class TestDecoding:
    def test_decodes_a_valid_jpeg_to_bgr(self) -> None:
        image = decode_image(make_jpeg(100, 50), max_pixels=50_000_000)
        assert image.shape == (50, 100, 3)
        assert image.dtype == np.uint8

    def test_validate_header_returns_dimensions_without_decoding(self) -> None:
        assert validate_image_header(make_jpeg(320, 240), 50_000_000) == (320, 240)

    def test_decode_pixels_rejects_truncated_data(self) -> None:
        """Header parses, pixel data is cut off mid-stream."""
        truncated = make_jpeg(256, 256)[:60]
        with pytest.raises(ImageProcessingError, match="could not be decoded"):
            decode_pixels(truncated)

    def test_decode_image_enforces_the_pixel_budget(self) -> None:
        with pytest.raises(PayloadTooLargeError):
            decode_image(make_jpeg(1000, 1000), max_pixels=100_000)


class TestStoragePaths:
    def test_generates_a_uuid_filename(self, tmp_path: Path) -> None:
        path = build_storage_path(tmp_path, ".jpg")
        assert path.suffix == ".jpg"
        assert len(path.stem) == 32  # uuid4().hex

    def test_generates_unique_names(self, tmp_path: Path) -> None:
        names = {build_storage_path(tmp_path, ".jpg").name for _ in range(100)}
        assert len(names) == 100

    def test_normalises_a_suffix_without_a_dot(self, tmp_path: Path) -> None:
        assert build_storage_path(tmp_path, "png").suffix == ".png"

    def test_result_stays_inside_the_upload_directory(self, tmp_path: Path) -> None:
        path = build_storage_path(tmp_path, ".jpg")
        assert path.resolve().is_relative_to(tmp_path.resolve())

    @pytest.mark.parametrize(
        "hostile",
        [
            "../../../etc/passwd",
            "..\\..\\windows\\system32\\cmd.exe",
            "/etc/shadow",
            "CON",
            "file\x00.jpg",
        ],
    )
    def test_client_filenames_never_influence_storage(
        self, tmp_path: Path, hostile: str
    ) -> None:
        """Names are generated, not sanitised.

        Sanitising is a blocklist problem -- traversal, NUL bytes, Windows
        reserved names, Unicode lookalikes. Generating the name makes the entire
        class unreachable, which is what this asserts.
        """
        path = build_storage_path(tmp_path, ".jpg")
        assert hostile not in str(path)
        assert path.parent.resolve() == tmp_path.resolve()
