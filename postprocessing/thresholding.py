from __future__ import annotations

import torch


def filter_by_threshold(values: torch.Tensor, threshold: float) -> torch.Tensor:
    return values > threshold