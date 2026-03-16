import torch
from PIL import Image

from vision_detection_utils import (
    DEFAULT_COLOR_PALETTE,
    ModelOutput,
    draw_boxes_on_image,
    post_process_object_detection,
)

image = Image.new("RGB", (640, 640), color="white")

logits = torch.tensor(
    [
        [
            [5.2, 0.2, -0.7],
            [0.1, 4.7, -0.3],
        ]
    ],
    dtype=torch.float32,
)

pred_boxes = torch.tensor(
    [
        [
            [0.50, 0.50, 0.25, 0.25],
            [0.25, 0.25, 0.10, 0.10],
        ]
    ],
    dtype=torch.float32,
)

id2label = {0: "trash", 1: "bin", 2: "hand"}

outputs = ModelOutput(logits=logits, pred_boxes=pred_boxes)
results = post_process_object_detection(
    outputs=outputs,
    threshold=0.5,
    target_sizes=torch.tensor([[640, 640]]),
)

result = results[0]
labels = [id2label[idx.item()] for idx in result["labels"]]
colors = [DEFAULT_COLOR_PALETTE.get(label, (255, 0, 0)) for label in labels]
labels_with_scores = [
    f"{label} ({score.item():.3f})"
    for label, score in zip(labels, result["scores"])
]

image_with_boxes = draw_boxes_on_image(
    image=image,
    boxes=result["boxes"].tolist(),
    labels=labels_with_scores,
    colors=colors,
)

image_with_boxes.save("example_detection_output.png")
print("Saved example_detection_output.png")