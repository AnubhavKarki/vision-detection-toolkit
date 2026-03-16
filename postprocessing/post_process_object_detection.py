from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from ..bbox.box_convert import box_convert
from .label_processing import box_indices_from_flat_indices, labels_from_flat_indices
from .score_filtering import sigmoid_topk_scores, softmax_topk_scores
from .thresholding import filter_by_threshold


@dataclass
class ModelOutput:
    logits: torch.Tensor
    pred_boxes: torch.Tensor


def _to_absolute_xyxy(boxes_cxcywh_normalized: torch.Tensor, image_size: Sequence[int]) -> torch.Tensor:
    height, width = image_size
    boxes_xyxy_normalized = torch.as_tensor(
        box_convert(boxes_cxcywh_normalized, in_fmt="cxcywh", out_fmt="xyxy"),
        dtype=torch.float32,
    )
    scale = torch.tensor([width, height, width, height], dtype=torch.float32, device=boxes_xyxy_normalized.device)
    return boxes_xyxy_normalized * scale


@torch.no_grad()
def post_process_object_detection(
    outputs: ModelOutput,
    threshold: float = 0.5,
    target_sizes: torch.Tensor | None = None,
    top_k: int = 100,
    use_focal_loss: bool = True,
) -> list[dict[str, torch.Tensor]]:
    """
    Manual implementation of object detection post-processing for DETR-style models.

    Args:
        outputs: ModelOutput containing `logits` and `pred_boxes`.
        threshold: Confidence threshold.
        target_sizes: Tensor of shape [batch_size, 2] in (height, width).
        top_k: Number of top candidates to inspect.
        use_focal_loss: If True, applies sigmoid-based multi-label scoring.
                        If False, applies softmax over classes.

    Returns:
        A list of dictionaries with keys: `scores`, `labels`, `boxes`.
    """
    logits = outputs.logits
    pred_boxes = outputs.pred_boxes

    if logits.ndim != 3:
        raise ValueError("Expected logits to have shape [batch_size, num_queries, num_classes].")
    if pred_boxes.ndim != 3 or pred_boxes.shape[-1] != 4:
        raise ValueError("Expected pred_boxes to have shape [batch_size, num_queries, 4].")

    batch_size, _, num_classes = logits.shape

    if target_sizes is None:
        raise ValueError("target_sizes must be provided in (height, width) format for each image.")

    if len(target_sizes) != batch_size:
        raise ValueError("target_sizes length must match batch size.")

    if use_focal_loss:
        top_scores, top_indices = sigmoid_topk_scores(logits, k=top_k)
    else:
        top_scores, top_indices = softmax_topk_scores(logits, k=top_k)

    results: list[dict[str, torch.Tensor]] = []

    for batch_idx in range(batch_size):
        batch_scores = top_scores[batch_idx]
        batch_indices = top_indices[batch_idx]

        keep_mask = filter_by_threshold(batch_scores, threshold)
        filtered_scores = batch_scores[keep_mask]

        if filtered_scores.numel() == 0:
            results.append(
                {
                    "scores": torch.empty(0, dtype=torch.float32),
                    "labels": torch.empty(0, dtype=torch.long),
                    "boxes": torch.empty((0, 4), dtype=torch.float32),
                }
            )
            continue

        filtered_indices = batch_indices[keep_mask]
        filtered_labels = labels_from_flat_indices(filtered_indices, num_classes)
        filtered_box_indices = box_indices_from_flat_indices(filtered_indices, num_classes)

        selected_boxes_cxcywh = pred_boxes[batch_idx][filtered_box_indices]
        absolute_boxes_xyxy = _to_absolute_xyxy(
            boxes_cxcywh_normalized=selected_boxes_cxcywh,
            image_size=target_sizes[batch_idx],
        )

        sorted_scores, order = torch.sort(filtered_scores, descending=True)
        sorted_labels = filtered_labels[order]
        sorted_boxes = absolute_boxes_xyxy[order]

        results.append(
            {
                "scores": sorted_scores.cpu(),
                "labels": sorted_labels.cpu(),
                "boxes": sorted_boxes.cpu(),
            }
        )

    return results