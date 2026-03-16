"""Tests for visualization utilities."""

from PIL import Image

from visualization.color_palette import DEFAULT_COLOR_PALETTE, normalize_rgb
from visualization.draw_boxes import draw_boxes_on_image


def test_color_palette_ecovision_classes():
    expected = {"bin", "trash", "hand", "trash_arm", "not_bin", "not_trash", "not_hand"}
    assert set(DEFAULT_COLOR_PALETTE.keys()) == expected


def test_normalize_rgb():
    assert normalize_rgb((255, 0, 0)) == (1.0, 0.0, 0.0)
    assert normalize_rgb((0, 128, 255)) == (0.0, 128 / 255, 1.0)


def test_draw_boxes_on_image():
    image = Image.new("RGB", (100, 100), color="white")
    boxes = [[10, 10, 50, 50], [60, 60, 90, 90]]
    result = draw_boxes_on_image(image, boxes)
    assert result.size == image.size


def test_draw_boxes_with_labels_and_colors():
    image = Image.new("RGB", (100, 100), color="white")
    boxes = [[10, 10, 50, 50]]
    labels = ["trash"]
    colors = [DEFAULT_COLOR_PALETTE["trash"]]
    result = draw_boxes_on_image(image, boxes, labels=labels, colors=colors)
    assert result.size == image.size
