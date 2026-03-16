"""
Compatibility alias for vision-detection-toolkit.

Use: from vision_detection_utils import box_convert, post_process_object_detection, ...
"""

from bbox.box_convert import box_convert
from bbox.bbox_formats import SUPPORTED_BBOX_FORMATS
from bbox.bbox_scaling import (
    scale_boxes,
    normalize_boxes,
    denormalize_boxes,
    resize_boxes,
)
from postprocessing.post_process_object_detection import (
    ModelOutput,
    post_process_object_detection,
)
from visualization.color_palette import DEFAULT_COLOR_PALETTE, normalize_rgb
from visualization.draw_boxes import draw_boxes_on_image

__all__ = [
    "box_convert",
    "SUPPORTED_BBOX_FORMATS",
    "scale_boxes",
    "normalize_boxes",
    "denormalize_boxes",
    "resize_boxes",
    "ModelOutput",
    "post_process_object_detection",
    "DEFAULT_COLOR_PALETTE",
    "normalize_rgb",
    "draw_boxes_on_image",
]
