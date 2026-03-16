"""Tests for manual object detection post-processing (EcoVision workflow)."""

import torch

from postprocessing.post_process_object_detection import (
    ModelOutput,
    post_process_object_detection,
)


def test_post_process_object_detection_shapes():
    logits = torch.tensor(
        [[[5.0, 0.1], [0.2, 4.5], [0.1, 0.1]]],
        dtype=torch.float32,
    )
    pred_boxes = torch.tensor(
        [[[0.5, 0.5, 0.2, 0.2], [0.25, 0.25, 0.1, 0.1], [0.8, 0.8, 0.05, 0.05]]],
        dtype=torch.float32,
    )

    outputs = ModelOutput(logits=logits, pred_boxes=pred_boxes)
    results = post_process_object_detection(
        outputs=outputs,
        threshold=0.5,
        target_sizes=torch.tensor([[640, 640]]),
        top_k=10,
    )

    assert isinstance(results, list)
    assert len(results) == 1
    assert "scores" in results[0]
    assert "labels" in results[0]
    assert "boxes" in results[0]
    assert results[0]["boxes"].shape[-1] == 4


def test_post_process_returns_empty_when_threshold_too_high():
    logits = torch.zeros((1, 2, 3), dtype=torch.float32)
    pred_boxes = torch.tensor(
        [[[0.5, 0.5, 0.2, 0.2], [0.25, 0.25, 0.1, 0.1]]],
        dtype=torch.float32,
    )

    outputs = ModelOutput(logits=logits, pred_boxes=pred_boxes)
    results = post_process_object_detection(
        outputs=outputs,
        threshold=0.999,
        target_sizes=torch.tensor([[640, 640]]),
        top_k=10,
    )

    assert results[0]["scores"].numel() == 0
    assert results[0]["labels"].numel() == 0
    assert results[0]["boxes"].shape == (0, 4)


def test_post_process_boxes_xyxy_absolute():
    """Boxes should be XYXY in absolute pixel coordinates."""
    logits = torch.tensor([[[10.0, -5.0]]], dtype=torch.float32)
    pred_boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]], dtype=torch.float32)

    outputs = ModelOutput(logits=logits, pred_boxes=pred_boxes)
    results = post_process_object_detection(
        outputs=outputs,
        threshold=0.5,
        target_sizes=torch.tensor([[100, 200]]),
        top_k=1,
    )

    boxes = results[0]["boxes"]
    assert boxes.shape == (1, 4)
    x1, y1, x2, y2 = boxes[0].tolist()
    assert x2 > x1 and y2 > y1
    assert 0 <= x1 <= 200 and 0 <= x2 <= 200
    assert 0 <= y1 <= 100 and 0 <= y2 <= 100


def test_post_process_scores_sorted_descending():
    logits = torch.tensor(
        [[[2.0, 3.0], [4.0, 1.0], [1.0, 5.0]]],
        dtype=torch.float32,
    )
    pred_boxes = torch.tensor(
        [
            [
                [0.5, 0.5, 0.2, 0.2],
                [0.25, 0.25, 0.1, 0.1],
                [0.8, 0.8, 0.05, 0.05],
            ]
        ],
        dtype=torch.float32,
    )

    outputs = ModelOutput(logits=logits, pred_boxes=pred_boxes)
    results = post_process_object_detection(
        outputs=outputs,
        threshold=0.5,
        target_sizes=torch.tensor([[640, 640]]),
        top_k=5,
    )

    scores = results[0]["scores"]
    if scores.numel() > 1:
        for i in range(len(scores) - 1):
            assert scores[i].item() >= scores[i + 1].item()
