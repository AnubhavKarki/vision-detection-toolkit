from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Tuple


@dataclass
class SingleCOCOAnnotation:
    image_id: int
    category_id: int
    bbox: List[float]
    area: float = 0.0
    iscrowd: int = 0

    def __post_init__(self) -> None:
        if len(self.bbox) != 4:
            raise ValueError(f"bbox must contain exactly 4 values, got {len(self.bbox)}")


@dataclass
class ImageCOCOAnnotations:
    image_id: int
    annotations: List[SingleCOCOAnnotation]


def format_image_annotations_as_coco(
    image_id: int,
    categories: List[int],
    areas: List[float],
    bboxes: List[Tuple[float, float, float, float]],
) -> dict:
    coco_format_annotations = [
        asdict(
            SingleCOCOAnnotation(
                image_id=image_id,
                category_id=category,
                bbox=list(bbox),
                area=area,
            )
        )
        for category, area, bbox in zip(categories, areas, bboxes)
    ]

    return asdict(
        ImageCOCOAnnotations(
            image_id=image_id,
            annotations=coco_format_annotations,
        )
    )