"""
Bounding box format definitions and validation helpers.

Supported formats (EcoVision / DETR-style):
- xywh:  (x, y, width, height) - top-left corner + dimensions
- xyxy:  (x1, y1, x2, y2) - top-left and bottom-right corners
- cxcywh: (center_x, center_y, width, height) - center + dimensions (normalized in [0,1] for model outputs)
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch


SUPPORTED_BBOX_FORMATS = {"xywh", "xyxy", "cxcywh"}

ArrayLike = Union[list, np.ndarray, torch.Tensor]


def validate_bbox_format(fmt: str) -> None:
    """Raise ValueError if format is not supported."""
    if fmt not in SUPPORTED_BBOX_FORMATS:
        raise ValueError(
            f"Unsupported bounding box format '{fmt}'. "
            f"Supported formats: {sorted(SUPPORTED_BBOX_FORMATS)}"
        )


def validate_boxes_shape(boxes: ArrayLike) -> None:
    """Raise ValueError if boxes do not have valid shape (N, 4) or (4,)."""
    if isinstance(boxes, list):
        if len(boxes) == 0:
            raise ValueError("Boxes list cannot be empty.")
        if isinstance(boxes[0], list):
            for box in boxes:
                if len(box) != 4:
                    raise ValueError("Each bounding box must contain exactly 4 values.")
        else:
            if len(boxes) != 4:
                raise ValueError("A single bounding box must contain exactly 4 values.")
        return

    if isinstance(boxes, np.ndarray):
        if boxes.ndim == 1 and boxes.shape[0] != 4:
            raise ValueError("A single bounding box must contain exactly 4 values.")
        if boxes.ndim == 2 and boxes.shape[1] != 4:
            raise ValueError("Boxes array must have shape (N, 4).")
        if boxes.ndim not in (1, 2):
            raise ValueError("Boxes array must be 1D or 2D.")
        return

    if isinstance(boxes, torch.Tensor):
        if boxes.ndim == 1 and boxes.shape[0] != 4:
            raise ValueError("A single bounding box must contain exactly 4 values.")
        if boxes.ndim == 2 and boxes.shape[1] != 4:
            raise ValueError("Boxes tensor must have shape (N, 4).")
        if boxes.ndim not in (1, 2):
            raise ValueError("Boxes tensor must be 1D or 2D.")
        return

    raise TypeError("Boxes must be a list, numpy.ndarray, or torch.Tensor.")
