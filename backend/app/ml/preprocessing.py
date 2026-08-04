"""Image preprocessing: letterbox resize -> normalized NCHW float32 tensor.

Pure functions, no I/O and no global state. This module is mirrored in
TypeScript at `frontend/src/ml/preprocessing.ts` for in-browser inference; the
parity test asserts the two produce equivalent tensors. Any change here must be
made there too, or the parity test will fail (which is the point).
"""

from __future__ import annotations

import cv2
import numpy as np

from app.ml.constants import DEFAULT_INPUT_SIZE, LETTERBOX_COLOR
from app.ml.types import LetterboxTransform


def letterbox(
    image: np.ndarray,
    size: int = DEFAULT_INPUT_SIZE,
    color: tuple[int, int, int] = LETTERBOX_COLOR,
) -> tuple[np.ndarray, LetterboxTransform]:
    """Resize preserving aspect ratio, then pad to a square `size` x `size`.

    Aspect ratio is preserved because distorting it measurably degrades
    detection quality on non-square inputs. The padding is split evenly between
    opposite sides so the image stays centred.

    Returns the padded image and the transform needed to map boxes back to the
    original coordinate space.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 BGR image, got shape {image.shape}")

    original_height, original_width = image.shape[:2]
    if original_height == 0 or original_width == 0:
        raise ValueError("image has a zero dimension")

    ratio = min(size / original_height, size / original_width)

    # round() rather than int(): truncation biases every resize slightly small
    # and shifts box coordinates by up to a pixel after the inverse transform.
    unpadded_w = round(original_width * ratio)
    unpadded_h = round(original_height * ratio)

    total_pad_w = size - unpadded_w
    total_pad_h = size - unpadded_h
    pad_x = total_pad_w / 2
    pad_y = total_pad_h / 2

    if (original_width, original_height) != (unpadded_w, unpadded_h):
        # INTER_LINEAR matches the Ultralytics default; INTER_AREA would be
        # sharper when downscaling but would diverge from the reference pipeline.
        image = cv2.resize(
            image, (unpadded_w, unpadded_h), interpolation=cv2.INTER_LINEAR
        )

    # Asymmetric split when the padding is odd, so the total always lands on `size`.
    top = round(pad_y - 0.1)
    bottom = total_pad_h - top
    left = round(pad_x - 0.1)
    right = total_pad_w - left

    padded = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )

    transform = LetterboxTransform(
        ratio=ratio,
        pad_x=left,
        pad_y=top,
        original_width=original_width,
        original_height=original_height,
    )
    return padded, transform


def to_input_tensor(padded_bgr: np.ndarray) -> np.ndarray:
    """Convert a letterboxed BGR uint8 image to the NCHW float32 tensor ORT wants.

    BGR->RGB, scale to [0,1], HWC->CHW, add batch dim.
    """
    rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = tensor.transpose(2, 0, 1)[np.newaxis, ...]
    # ORT copies non-contiguous input anyway; doing it here makes the cost visible.
    return np.ascontiguousarray(tensor)


def preprocess(
    image_bgr: np.ndarray, size: int = DEFAULT_INPUT_SIZE
) -> tuple[np.ndarray, LetterboxTransform]:
    """Full preprocessing pass: BGR image -> (input tensor, inverse transform)."""
    padded, transform = letterbox(image_bgr, size=size)
    return to_input_tensor(padded), transform
