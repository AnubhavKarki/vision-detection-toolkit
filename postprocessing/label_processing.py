from __future__ import annotations

import torch


def labels_from_flat_indices(flat_indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    return flat_indices % num_classes


def box_indices_from_flat_indices(flat_indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    return flat_indices // num_classes