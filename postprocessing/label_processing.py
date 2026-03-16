"""
Label and box index derivation from flattened top-k indices.

Faithful to EcoVision manual workflow:
- Flattened index = query_index * num_classes + class_index
- label = flat_index % num_classes
- box_index = flat_index // num_classes
"""

from __future__ import annotations

import torch


def labels_from_flat_indices(flat_indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Derive predicted class labels from flattened top-k indices.

    flat_index encodes (query_idx, class_idx) as query_idx * num_classes + class_idx.
    """
    return flat_indices % num_classes


def box_indices_from_flat_indices(flat_indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Derive query/box indices from flattened top-k indices.
    """
    return flat_indices // num_classes