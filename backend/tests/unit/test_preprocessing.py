"""Unit tests for letterbox preprocessing.

These are the highest-value tests in the project. The letterbox transform and
its inverse are where coordinate bugs hide: they produce boxes that are visibly
"almost right", which is far harder to notice than a crash.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.ml.constants import LETTERBOX_COLOR
from app.ml.preprocessing import letterbox, preprocess, to_input_tensor


def make_image(width: int, height: int, value: int = 200) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


class TestLetterbox:
    @pytest.mark.parametrize(
        ("width", "height"),
        [(640, 640), (1920, 1080), (480, 640), (100, 3000), (3000, 100), (7, 13)],
    )
    def test_output_is_always_square_target_size(self, width: int, height: int) -> None:
        padded, _ = letterbox(make_image(width, height), size=640)
        assert padded.shape == (640, 640, 3)

    @pytest.mark.parametrize(("width", "height"), [(1920, 1080), (640, 480), (333, 777)])
    def test_aspect_ratio_is_preserved(self, width: int, height: int) -> None:
        """Content must scale uniformly; only padding differs per axis."""
        _, transform = letterbox(make_image(width, height), size=640)
        scaled_w = width * transform.ratio
        scaled_h = height * transform.ratio
        original_aspect = width / height
        scaled_aspect = scaled_w / scaled_h
        assert scaled_aspect == pytest.approx(original_aspect, rel=1e-6)

    def test_ratio_never_upscales_past_target(self) -> None:
        _, transform = letterbox(make_image(6000, 4000), size=640)
        assert transform.ratio < 1.0

    def test_small_image_is_upscaled(self) -> None:
        _, transform = letterbox(make_image(64, 64), size=640)
        assert transform.ratio == pytest.approx(10.0)

    def test_padding_uses_the_conventional_fill_colour(self) -> None:
        """114 is the YOLO convention; the TS pipeline must match it exactly."""
        padded, transform = letterbox(make_image(1280, 640), size=640)
        assert transform.pad_y > 0, "a 2:1 image must be padded vertically"
        top_row = padded[0]
        assert np.all(top_row == np.array(LETTERBOX_COLOR, dtype=np.uint8))

    def test_wide_image_pads_vertically_only(self) -> None:
        _, transform = letterbox(make_image(1280, 640), size=640)
        assert transform.pad_x == 0
        assert transform.pad_y > 0

    def test_tall_image_pads_horizontally_only(self) -> None:
        _, transform = letterbox(make_image(640, 1280), size=640)
        assert transform.pad_x > 0
        assert transform.pad_y == 0

    def test_square_image_needs_no_padding(self) -> None:
        _, transform = letterbox(make_image(800, 800), size=640)
        assert transform.pad_x == 0
        assert transform.pad_y == 0
        assert transform.ratio == pytest.approx(0.8)

    def test_transform_records_original_dimensions(self) -> None:
        _, transform = letterbox(make_image(1920, 1080), size=640)
        assert transform.original_width == 1920
        assert transform.original_height == 1080

    def test_odd_padding_still_fills_the_target_exactly(self) -> None:
        """An odd total pad can't split evenly; the halves must still sum right."""
        padded, _ = letterbox(make_image(641, 640), size=640)
        assert padded.shape[:2] == (640, 640)

    @pytest.mark.parametrize(
        "bad", [np.zeros((10, 10), np.uint8), np.zeros((10, 10, 4), np.uint8)]
    )
    def test_rejects_non_bgr_input(self, bad: np.ndarray) -> None:
        with pytest.raises(ValueError, match="HxWx3"):
            letterbox(bad)

    def test_rejects_zero_dimension_image(self) -> None:
        with pytest.raises(ValueError, match="zero dimension"):
            letterbox(np.zeros((0, 640, 3), dtype=np.uint8))


class TestToInputTensor:
    def test_produces_nchw_float32(self) -> None:
        tensor = to_input_tensor(make_image(640, 640))
        assert tensor.shape == (1, 3, 640, 640)
        assert tensor.dtype == np.float32

    def test_values_are_normalised_to_unit_range(self) -> None:
        tensor = to_input_tensor(make_image(640, 640, value=255))
        assert tensor.min() >= 0.0
        assert tensor.max() <= 1.0
        assert tensor.max() == pytest.approx(1.0)

    def test_converts_bgr_to_rgb(self) -> None:
        """A pure-blue BGR image must land in the R... no, the B channel of RGB.

        BGR (255,0,0) is blue. After conversion it is RGB (0,0,255), so channel
        index 2 carries the signal. Getting this backwards silently degrades
        accuracy without ever raising.
        """
        blue_bgr = np.zeros((640, 640, 3), dtype=np.uint8)
        blue_bgr[:, :, 0] = 255
        tensor = to_input_tensor(blue_bgr)
        assert tensor[0, 0].max() == pytest.approx(0.0)  # R empty
        assert tensor[0, 1].max() == pytest.approx(0.0)  # G empty
        assert tensor[0, 2].max() == pytest.approx(1.0)  # B carries it

    def test_output_is_contiguous(self) -> None:
        assert to_input_tensor(make_image(640, 640)).flags["C_CONTIGUOUS"]


class TestPreprocessPipeline:
    def test_returns_tensor_and_transform(self) -> None:
        tensor, transform = preprocess(make_image(1920, 1080))
        assert tensor.shape == (1, 3, 640, 640)
        assert transform.original_width == 1920

    @pytest.mark.parametrize("size", [320, 416, 640])
    def test_honours_configured_input_size(self, size: int) -> None:
        tensor, _ = preprocess(make_image(1000, 800), size=size)
        assert tensor.shape == (1, 3, size, size)

    def test_is_deterministic(self) -> None:
        image = make_image(1280, 720)
        first, _ = preprocess(image)
        second, _ = preprocess(image)
        np.testing.assert_array_equal(first, second)

    def test_does_not_mutate_the_input(self) -> None:
        """Callers reuse frames across models; mutation here would corrupt them."""
        image = make_image(1280, 720)
        original = image.copy()
        preprocess(image)
        np.testing.assert_array_equal(image, original)
