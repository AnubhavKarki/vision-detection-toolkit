import torch

from bbox.box_convert import box_convert


def test_xywh_to_xyxy():
    boxes = torch.tensor([[10, 20, 30, 40]], dtype=torch.float32)
    converted = box_convert(boxes, in_fmt="xywh", out_fmt="xyxy")
    expected = torch.tensor([[10, 20, 40, 60]], dtype=torch.float32)
    assert torch.allclose(converted, expected)


def test_xyxy_to_cxcywh():
    boxes = torch.tensor([[10, 20, 40, 60]], dtype=torch.float32)
    converted = box_convert(boxes, in_fmt="xyxy", out_fmt="cxcywh")
    expected = torch.tensor([[25, 40, 30, 40]], dtype=torch.float32)
    assert torch.allclose(converted, expected)


def test_cxcywh_to_xywh():
    boxes = torch.tensor([[25, 40, 30, 40]], dtype=torch.float32)
    converted = box_convert(boxes, in_fmt="cxcywh", out_fmt="xywh")
    expected = torch.tensor([[10, 20, 30, 40]], dtype=torch.float32)
    assert torch.allclose(converted, expected)