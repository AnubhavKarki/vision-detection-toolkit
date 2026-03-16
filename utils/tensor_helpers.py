from __future__ import annotations

from typing import Any

import numpy as np
import torch


def to_tensor(value: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(dtype=dtype)
    if isinstance(value, np.ndarray):
        return torch.tensor(value, dtype=dtype)
    return torch.tensor(value, dtype=dtype)


def count_parameters(model) -> dict[str, int]:
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_parameters = sum(p.numel() for p in model.parameters())
    non_trainable_parameters = total_parameters - trainable_parameters

    return {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "non_trainable_parameters": non_trainable_parameters,
    }