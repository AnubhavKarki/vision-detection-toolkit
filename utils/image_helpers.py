from __future__ import annotations

from typing import Union

import numpy as np
import torch
from PIL import Image


def half_image(image: Image.Image) -> Image.Image:
    width, height = image.size
    return image.resize((width // 2, height // 2))


def half_boxes(boxes: Union[list, np.ndarray, torch.Tensor]):
    if isinstance(boxes, list):
        if len(boxes) == 0:
            return boxes
        if isinstance(boxes[0], list):
            return [[coord / 2 for coord in box] for box in boxes]
        return [coord / 2 for coord in boxes]

    if isinstance(boxes, np.ndarray):
        return boxes / 2

    if isinstance(boxes, torch.Tensor):
        return boxes / 2

    raise TypeError("Unsupported bbox type. Expected list, numpy.ndarray, or torch.Tensor.")


def get_image_dimensions_from_pil(image: Image.Image) -> torch.Tensor:
    width, height = image.size
    return torch.tensor([height, width], dtype=torch.int64)