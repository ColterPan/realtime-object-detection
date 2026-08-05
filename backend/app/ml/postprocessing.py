"""Postprocessing: raw YOLOv8 ONNX output -> Detection objects in image space.

Pure functions. Mirrored in TypeScript at `frontend/src/ml/postprocessing.ts`.

Output tensor layout (the part most people get wrong):
    YOLOv8 emits (1, 4 + num_classes, num_anchors) -- e.g. (1, 84, 8400) at 640px.
    Rows 0..3 are box centre-x, centre-y, width, height in letterboxed pixels.
    Rows 4.. are per-class scores. There is **no objectness row** -- that was
    YOLOv5. Multiplying by a non-existent objectness column is the classic
    porting bug and silently halves every confidence.
"""

from __future__ import annotations

import cv2
import numpy as np

from app.ml.constants import NMS_CLASS_OFFSET
from app.ml.types import BoundingBox, Detection, LetterboxTransform


def decode_predictions(
    raw_output: np.ndarray,
    confidence_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split raw model output into (boxes_xyxy, scores, class_ids), pre-NMS.

    Boxes are returned in *letterboxed* coordinates; call `scale_boxes` to map
    them back. Filtering by confidence here rather than after NMS keeps the NMS
    input small, which matters because 8400 anchors is the common case.
    """
    if raw_output.ndim == 3:
        raw_output = raw_output[0]
    if raw_output.ndim != 2:
        raise ValueError(f"expected 2D or 3D model output, got shape {raw_output.shape}")

    # (4 + num_classes, num_anchors) -> (num_anchors, 4 + num_classes)
    predictions = raw_output.T

    if predictions.shape[1] < 5:
        raise ValueError(
            f"model output has {predictions.shape[1]} columns; expected 4 box "
            "coords plus at least one class score"
        )

    boxes_cxcywh = predictions[:, :4]
    class_scores = predictions[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(class_scores.shape[0]), class_ids]

    keep = confidences >= confidence_threshold
    if not np.any(keep):
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    return (
        cxcywh_to_xyxy(boxes_cxcywh[keep]),
        confidences[keep].astype(np.float32),
        class_ids[keep].astype(np.int64),
    )


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Centre/size box format -> corner format. Vectorised, allocation-free-ish."""
    if boxes.size == 0:
        return np.empty((0, 4), dtype=np.float32)

    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    half_w, half_h = w / 2.0, h / 2.0
    return np.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], axis=1).astype(
        np.float32
    )


def non_max_suppression(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
    score_threshold: float,
    class_agnostic: bool = False,
) -> np.ndarray:
    """Non-maximum suppression. Returns the indices to keep.

    Class-aware by default. `cv2.dnn.NMSBoxes` is class-agnostic, which would
    wrongly suppress a person standing in front of a car when their boxes
    overlap. Shifting each class into its own coordinate band by
    `class_id * NMS_CLASS_OFFSET` makes boxes of different classes
    non-overlapping by construction, so a single agnostic pass behaves
    class-aware. Offsets are applied to a copy and discarded.

    `class_agnostic=True` skips the offset, so overlapping boxes suppress each
    other REGARDLESS of class and only the highest-scoring label survives. That
    is wrong for genuinely overlapping distinct objects, but right for the
    opposite failure: one out-of-vocabulary object (a strap, say) collecting
    five overlapping guesses -- tie, scissors, tie, tie -- because no COCO class
    fits it. Offered as a per-request option, not a default, because the two
    situations are indistinguishable from the boxes alone and only the caller
    knows which they are looking at.
    """
    if boxes_xyxy.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    if class_agnostic:
        shifted = boxes_xyxy
    else:
        offsets = (class_ids * NMS_CLASS_OFFSET).astype(np.float32)[:, np.newaxis]
        shifted = boxes_xyxy + offsets

    # OpenCV expects [x, y, width, height].
    widths = shifted[:, 2] - shifted[:, 0]
    heights = shifted[:, 3] - shifted[:, 1]
    cv_boxes = np.stack([shifted[:, 0], shifted[:, 1], widths, heights], axis=1)

    indices = cv2.dnn.NMSBoxes(
        bboxes=cv_boxes.tolist(),
        scores=scores.astype(np.float32).tolist(),
        score_threshold=float(score_threshold),
        nms_threshold=float(iou_threshold),
    )

    if indices is None or len(indices) == 0:
        return np.empty((0,), dtype=np.int64)

    # OpenCV has returned both (N,) and (N,1) across versions; normalise.
    return np.asarray(indices, dtype=np.int64).reshape(-1)


def scale_boxes(boxes_xyxy: np.ndarray, transform: LetterboxTransform) -> np.ndarray:
    """Map boxes from letterboxed space back to original image pixels.

    Inverse of `letterbox`: remove the padding offset, undo the scale, then clip
    to the image bounds. Clipping matters because boxes for objects touching the
    frame edge routinely extend a few pixels outside it.
    """
    if boxes_xyxy.size == 0:
        return np.empty((0, 4), dtype=np.float32)

    unpadded = boxes_xyxy.copy()
    unpadded[:, [0, 2]] -= transform.pad_x
    unpadded[:, [1, 3]] -= transform.pad_y
    unpadded /= transform.ratio

    # Strided slices (0::2 = x coords, 1::2 = y coords) are VIEWS, so `out=`
    # writes back into `unpadded`. Fancy indexing (`[:, [0, 2]]`) would return a
    # copy here and the clip would silently do nothing.
    np.clip(unpadded[:, 0::2], 0, transform.original_width, out=unpadded[:, 0::2])
    np.clip(unpadded[:, 1::2], 0, transform.original_height, out=unpadded[:, 1::2])
    return unpadded


def postprocess(
    raw_output: np.ndarray,
    transform: LetterboxTransform,
    class_names: tuple[str, ...],
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int = 100,
    class_agnostic: bool = False,
    allowed_classes: frozenset[str] | None = None,
) -> tuple[Detection, ...]:
    """Full postprocessing pass, sorted by descending confidence.

    `max_detections` caps the output at the highest-confidence N. YOLO can emit
    hundreds of boxes at a low threshold, and past a certain point they are
    noise that makes the result unreadable rather than information.

    `allowed_classes` filters to a caller-supplied set of class names, applied
    AFTER NMS so suppression still accounts for the objects being discarded.
    Filtering first would let a suppressed duplicate survive because its
    suppressor was removed.
    """
    boxes, scores, class_ids = decode_predictions(raw_output, confidence_threshold)
    keep = non_max_suppression(
        boxes,
        scores,
        class_ids,
        iou_threshold,
        confidence_threshold,
        class_agnostic=class_agnostic,
    )
    if keep.size == 0:
        return ()

    final_boxes = scale_boxes(boxes[keep], transform)
    final_scores = scores[keep]
    final_class_ids = class_ids[keep]

    detections = [
        Detection(
            class_id=int(class_id),
            class_name=(
                class_names[class_id]
                if 0 <= class_id < len(class_names)
                else f"class_{class_id}"
            ),
            confidence=float(score),
            bbox=BoundingBox(
                x1=float(box[0]), y1=float(box[1]), x2=float(box[2]), y2=float(box[3])
            ),
        )
        # strict=True encodes the invariant that all three arrays were indexed by
        # the same `keep` mask; a length mismatch would mean a postprocessing bug.
        for box, score, class_id in zip(
            final_boxes, final_scores, final_class_ids, strict=True
        )
    ]
    if allowed_classes is not None:
        detections = [d for d in detections if d.class_name in allowed_classes]

    detections.sort(key=lambda d: d.confidence, reverse=True)
    # Cap after sorting, so the survivors are the most confident ones rather
    # than whichever happened to come first out of NMS.
    return tuple(detections[:max_detections])
