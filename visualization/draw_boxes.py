"""
Draw bounding boxes and labels on images.

Supports XYXY format (absolute coordinates) as produced by post_process_object_detection.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont


def draw_boxes_on_image(
    image: Image.Image,
    boxes: Sequence[Sequence[float]],
    labels: Iterable[str] | None = None,
    colors: Sequence[tuple[int, int, int] | str] | None = None,
    width: int = 3,
) -> Image.Image:
    """
    Draw bounding boxes and optional labels on a PIL image.

    Boxes must be in XYXY format (x1, y1, x2, y2) in absolute pixel coordinates.
    """
    output = image.copy()
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()

    labels = list(labels) if labels is not None else [None] * len(boxes)
    colors = list(colors) if colors is not None else ["red"] * len(boxes)

    for box, label, color in zip(boxes, labels, colors):
        x1, y1, x2, y2 = box
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=width)
        if label is not None:
            draw.text((x1, max(0, y1 - 12)), str(label), fill=color, font=font)

    return output