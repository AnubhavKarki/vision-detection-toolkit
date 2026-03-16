"""
Score extraction and filtering for object detection post-processing.

Faithful to EcoVision manual workflow:
1. Apply sigmoid (focal-loss) or softmax to logits
2. Flatten to get per-class scores across all queries
3. Top-k selection for candidate detections
"""

from __future__ import annotations

import torch


def logits_to_scores_sigmoid(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert raw logits to probabilities via sigmoid (focal-loss style, multi-label).

    Shape: [batch, num_queries, num_classes] -> [batch, num_queries * num_classes]
    """
    return logits.sigmoid().flatten(1)


def logits_to_scores_softmax(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert raw logits to probabilities via softmax (excludes last class as no-object).

    Shape: [batch, num_queries, num_classes] -> [batch, num_queries * (num_classes-1)]
    """
    probs = logits.softmax(-1)[..., :-1]
    return probs.flatten(1)


def sigmoid_topk_scores(logits: torch.Tensor, k: int = 100) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Manual reproduction: sigmoid + flatten + topk.

    Returns (scores, flat_indices) for the top-k detections per batch.
    """
    flattened_scores = logits.sigmoid().flatten(1)
    k = min(k, flattened_scores.shape[-1])
    top_scores, top_indices = torch.topk(flattened_scores, k=k, dim=-1)
    return top_scores, top_indices


def softmax_topk_scores(logits: torch.Tensor, k: int = 100) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Manual reproduction: softmax (excl. last class) + flatten + topk.
    """
    probs = logits.softmax(-1)[..., :-1]
    flattened_scores = probs.flatten(1)
    k = min(k, flattened_scores.shape[-1])
    top_scores, top_indices = torch.topk(flattened_scores, k=k, dim=-1)
    return top_scores, top_indices