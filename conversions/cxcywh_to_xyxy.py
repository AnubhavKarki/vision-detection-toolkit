from __future__ import annotations

from typing import Sequence

import torch

from ..bbox.box_convert import box_convert


def convert_bbox_cxcywh_to_xyxy_absolute(
    boxes: torch.Tensor,
    image_size_target: Sequence[int],
) -> torch.Tensor:
    """
    Converts normalized CXCYWH boxes to absolute XYXY boxes.

    Args:
        boxes: Tensor of shape (N, 4) or (4,) in normalized CXCYWH format.
        image_size_target: (height, width)

    Returns:
        Tensor in absolute XYXY format.
    """
    boxes = torch.as_tensor(boxes, dtype=torch.float32)
    boxes_xyxy = torch.as_tensor(box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy"))

    image_height = float(image_size_target[0])
    image_width = float(image_size_target[1])

    scale = torch.tensor(
        [image_width, image_height, image_width, image_height],
        dtype=torch.float32,
    )

    return boxes_xyxy * scale