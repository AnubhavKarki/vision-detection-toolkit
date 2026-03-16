from __future__ import annotations

from typing import Union

import numpy as np
import torch

from .bbox_validation import validate_bbox_format, validate_boxes_shape


ArrayLike = Union[list, np.ndarray, torch.Tensor]


def _to_tensor(boxes: ArrayLike) -> tuple[torch.Tensor, str]:
    if isinstance(boxes, torch.Tensor):
        return boxes.clone().float(), "torch"
    if isinstance(boxes, np.ndarray):
        return torch.tensor(boxes, dtype=torch.float32), "numpy"
    if isinstance(boxes, list):
        return torch.tensor(boxes, dtype=torch.float32), "list"
    raise TypeError("Boxes must be a list, numpy.ndarray, or torch.Tensor.")


def _from_tensor(boxes: torch.Tensor, output_type: str) -> ArrayLike:
    if output_type == "torch":
        return boxes
    if output_type == "numpy":
        return boxes.numpy()
    if output_type == "list":
        return boxes.tolist()
    raise ValueError(f"Unsupported output type: {output_type}")


def _ensure_2d(boxes: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if boxes.ndim == 1:
        return boxes.unsqueeze(0), True
    return boxes, False


def _restore_shape(boxes: torch.Tensor, was_1d: bool) -> torch.Tensor:
    return boxes.squeeze(0) if was_1d else boxes


def box_convert(boxes: ArrayLike, in_fmt: str, out_fmt: str) -> ArrayLike:
    validate_bbox_format(in_fmt)
    validate_bbox_format(out_fmt)
    validate_boxes_shape(boxes)

    tensor_boxes, output_type = _to_tensor(boxes)
    tensor_boxes, was_1d = _ensure_2d(tensor_boxes)

    if in_fmt == out_fmt:
        return _from_tensor(_restore_shape(tensor_boxes, was_1d), output_type)

    x1 = y1 = x2 = y2 = None

    if in_fmt == "xywh":
        x = tensor_boxes[:, 0]
        y = tensor_boxes[:, 1]
        w = tensor_boxes[:, 2]
        h = tensor_boxes[:, 3]
        x1, y1, x2, y2 = x, y, x + w, y + h

    elif in_fmt == "xyxy":
        x1 = tensor_boxes[:, 0]
        y1 = tensor_boxes[:, 1]
        x2 = tensor_boxes[:, 2]
        y2 = tensor_boxes[:, 3]

    elif in_fmt == "cxcywh":
        cx = tensor_boxes[:, 0]
        cy = tensor_boxes[:, 1]
        w = tensor_boxes[:, 2]
        h = tensor_boxes[:, 3]
        x1 = cx - (w / 2.0)
        y1 = cy - (h / 2.0)
        x2 = cx + (w / 2.0)
        y2 = cy + (h / 2.0)

    xyxy = torch.stack([x1, y1, x2, y2], dim=1)

    if out_fmt == "xyxy":
        converted = xyxy
    elif out_fmt == "xywh":
        converted = torch.stack(
            [xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]],
            dim=1,
        )
    elif out_fmt == "cxcywh":
        converted = torch.stack(
            [
                (xyxy[:, 0] + xyxy[:, 2]) / 2.0,
                (xyxy[:, 1] + xyxy[:, 3]) / 2.0,
                xyxy[:, 2] - xyxy[:, 0],
                xyxy[:, 3] - xyxy[:, 1],
            ],
            dim=1,
        )
    else:
        raise ValueError(f"Unsupported output format: {out_fmt}")

    converted = _restore_shape(converted, was_1d)
    return _from_tensor(converted, output_type)