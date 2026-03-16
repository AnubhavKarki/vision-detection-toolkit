"""Tests for bounding box scaling and normalization."""

import torch

from bbox.bbox_scaling import denormalize_boxes, normalize_boxes, scale_boxes


def test_denormalize_boxes():
    boxes = torch.tensor([[0.5, 0.5, 1.0, 1.0]], dtype=torch.float32)
    image_size = (480, 640)
    result = denormalize_boxes(boxes, image_size)
    expected = torch.tensor([[320.0, 240.0, 640.0, 480.0]], dtype=torch.float32)
    assert torch.allclose(result, expected)


def test_normalize_boxes():
    boxes = torch.tensor([[320.0, 240.0, 640.0, 480.0]], dtype=torch.float32)
    image_size = (480, 640)
    result = normalize_boxes(boxes, image_size)
    expected = torch.tensor([[0.5, 0.5, 1.0, 1.0]], dtype=torch.float32)
    assert torch.allclose(result, expected)


def test_scale_boxes():
    boxes = torch.tensor([[10.0, 20.0, 30.0, 40.0]], dtype=torch.float32)
    scales = [2.0, 2.0, 2.0, 2.0]
    result = scale_boxes(boxes, scales)
    expected = torch.tensor([[20.0, 40.0, 60.0, 80.0]], dtype=torch.float32)
    assert torch.allclose(result, expected)
