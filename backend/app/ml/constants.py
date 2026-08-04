"""Model constants.

COCO class names are a *fallback*. The preferred source is the ONNX file's own
metadata, which Ultralytics populates on export (see `load_class_names`).
Reading from the model keeps class IDs correct if the model is ever swapped or
retrained on a different label set.
"""

from __future__ import annotations

# COCO 80 classes, in the index order YOLOv8 emits.
COCO_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

# Letterbox fill. 114 is the YOLO convention; changing it shifts results subtly,
# so the browser (TypeScript) pipeline must use the same value.
LETTERBOX_COLOR: tuple[int, int, int] = (114, 114, 114)

DEFAULT_INPUT_SIZE = 640

# Class-aware NMS is implemented by offsetting each class into its own coordinate
# band so boxes of different classes can never overlap. Must exceed any plausible
# image dimension.
NMS_CLASS_OFFSET = 100_000
