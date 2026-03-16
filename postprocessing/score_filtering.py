from __future__ import annotations

import torch


def sigmoid_topk_scores(logits: torch.Tensor, k: int = 100) -> tuple[torch.Tensor, torch.Tensor]:
    flattened_scores = logits.sigmoid().flatten(1)
    top_scores, top_indices = torch.topk(flattened_scores, k=k, dim=-1)
    return top_scores, top_indices


def softmax_topk_scores(logits: torch.Tensor, k: int = 100) -> tuple[torch.Tensor, torch.Tensor]:
    # Excludes last class which is often the "no object" class in DETR-style models.
    probs = logits.softmax(-1)[..., :-1]
    flattened_scores = probs.flatten(1)
    top_scores, top_indices = torch.topk(flattened_scores, k=k, dim=-1)
    return top_scores, top_indices