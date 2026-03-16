# vision-detection-toolkit

A reusable object detection utility library derived from the **EcoVision** project. It captures the hand-implemented logic for bounding box handling, post-processing of DETR-style model outputs, and visualization—without relying on black-box library implementations.

## Why This Repo Exists

EcoVision (`eco-vision/EcoVision.ipynb`) demonstrates transformer-based waste detection with a manual, educational implementation of:

- Bounding box format conversions (XYWH, XYXY, CXCYWH)
- Object detection post-processing: sigmoid/softmax on logits, top-k selection, label and box index derivation from flattened indices
- Converting normalized CXCYWH boxes to absolute XYXY for evaluation and visualization

This toolkit extracts that logic into a clean, modular, production-style codebase that you can reuse in other projects.

## Core Features

- **Manual bounding box conversion** — xywh ↔ xyxy ↔ cxcywh
- **Manual post-processing** — `post_process_object_detection()` that mirrors the EcoVision workflow:
  - Sigmoid (focal-loss) or softmax score extraction
  - Top-k filtering
  - Label derivation from flattened indices (`index % num_classes`)
  - Box index derivation (`index // num_classes`)
  - CXCYWH → XYXY conversion and scaling to target image size
- **Score filtering** — logits → scores, threshold and top-k support
- **Label processing** — derive labels and box indices from flattened top-k indices
- **Box scaling** — normalize/denormalize, resize boxes
- **Visualization** — EcoVision color palette and box drawing utilities

## Directory Structure

```
├── bbox
│   ├── box_convert.py      # Format conversions (xywh, xyxy, cxcywh)
│   ├── bbox_formats.py     # Supported formats and validation
│   └── bbox_scaling.py     # Scaling, normalize, denormalize, resize
│
├── postprocessing
│   ├── post_process_object_detection.py  # Main manual post-processing pipeline
│   ├── score_filtering.py               # Sigmoid/softmax, top-k
│   └── label_processing.py              # Labels and box indices from flat indices
│
├── visualization
│   ├── draw_boxes.py       # Draw boxes and labels on images
│   └── color_palette.py    # EcoVision palette (bin, trash, hand, trash_arm, etc.)
│
├── tests
├── examples
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

For development (editable install with `vision_detection_utils` import):

```bash
pip install -e .
```

Or run from the project root with `PYTHONPATH=.` so that `bbox`, `postprocessing`, and `visualization` are importable.

## Usage

### Bounding Box Conversion

```python
import torch
from bbox.box_convert import box_convert

boxes_xywh = torch.tensor([[10, 20, 50, 30]], dtype=torch.float32)
boxes_xyxy = box_convert(boxes_xywh, in_fmt="xywh", out_fmt="xyxy")
boxes_cxcywh = box_convert(boxes_xywh, in_fmt="xywh", out_fmt="cxcywh")
```

### Manual Post-Processing

```python
import torch
from postprocessing.post_process_object_detection import ModelOutput, post_process_object_detection

outputs = ModelOutput(logits=logits, pred_boxes=pred_boxes)
results = post_process_object_detection(
    outputs=outputs,
    threshold=0.5,
    target_sizes=torch.tensor([[height, width]]),
    top_k=100,
    use_focal_loss=True,
)

# results[i] = {"scores": ..., "labels": ..., "boxes": ...}  # XYXY absolute
```

### Visualization

```python
from visualization.color_palette import DEFAULT_COLOR_PALETTE
from visualization.draw_boxes import draw_boxes_on_image

# EcoVision classes: bin, trash, hand, trash_arm, not_bin, not_trash, not_hand
colors = [DEFAULT_COLOR_PALETTE.get(label, (255, 0, 0)) for label in labels]
image_with_boxes = draw_boxes_on_image(image, boxes, labels=labels, colors=colors)
```

## Running Tests

```bash
pytest tests/ -v
```

## License

MIT
