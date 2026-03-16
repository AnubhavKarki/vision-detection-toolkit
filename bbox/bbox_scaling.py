from __future__ import annotations

from typing import Sequence

import torch

from .box_convert import box_convert


def scale_boxes(boxes: torch.Tensor, scales: Sequence[float]) -> torch.Tensor:
    boxes = torch.as_tensor(boxes, dtype=torch.float32)
    scales = torch.as_tensor(scales, dtype=torch.float32)
    return boxes * scales


def normalize_boxes(boxes_xyxy_absolute: torch.Tensor, image_size: Sequence[int]) -> torch.Tensor:
    height, width = image_size
    boxes = torch.as_tensor(boxes_xyxy_absolute, dtype=torch.float32)
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    return boxes / scale


def denormalize_boxes(boxes_xyxy_normalized: torch.Tensor, image_size: Sequence[int]) -> torch.Tensor:
    height, width = image_size
    boxes = torch.as_tensor(boxes_xyxy_normalized, dtype=torch.float32)
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    return boxes * scale


def resize_boxes(
    boxes: torch.Tensor,
    original_size: Sequence[int],
    new_size: Sequence[int],
    in_fmt: str = "xyxy",
    out_fmt: str | None = None,
) -> torch.Tensor:
    boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
    boxes_xyxy = torch.as_tensor(box_convert(boxes_tensor, in_fmt=in_fmt, out_fmt="xyxy"))

    orig_h, orig_w = original_size
    new_h, new_w = new_size

    scale = torch.tensor(
        [new_w / orig_w, new_h / orig_h, new_w / orig_w, new_h / orig_h],
        dtype=torch.float32,
    )

    resized_xyxy = boxes_xyxy * scale
    final_fmt = out_fmt or in_fmt
    return torch.as_tensor(box_convert(resized_xyxy, in_fmt="xyxy", out_fmt=final_fmt))