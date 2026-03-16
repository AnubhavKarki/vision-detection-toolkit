from __future__ import annotations

from typing import Sequence

import torch


def normalize_xyxy_boxes(boxes: torch.Tensor, image_size: Sequence[int]) -> torch.Tensor:
    height, width = image_size
    boxes = torch.as_tensor(boxes, dtype=torch.float32)
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    return boxes / scale


def denormalize_xyxy_boxes(boxes: torch.Tensor, image_size: Sequence[int]) -> torch.Tensor:
    height, width = image_size
    boxes = torch.as_tensor(boxes, dtype=torch.float32)
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    return boxes * scale