import torch

from vision_detection_utils import ModelOutput, post_process_object_detection

logits = torch.tensor(
    [
        [
            [4.0, 0.1, -1.0],
            [0.3, 3.8, -0.5],
            [0.1, 0.2, 0.0],
        ]
    ],
    dtype=torch.float32,
)

pred_boxes = torch.tensor(
    [
        [
            [0.50, 0.50, 0.20, 0.20],
            [0.20, 0.20, 0.10, 0.10],
            [0.80, 0.80, 0.05, 0.05],
        ]
    ],
    dtype=torch.float32,
)

outputs = ModelOutput(logits=logits, pred_boxes=pred_boxes)
target_sizes = torch.tensor([[640, 640]])

results = post_process_object_detection(
    outputs=outputs,
    threshold=0.5,
    target_sizes=target_sizes,
    top_k=10,
    use_focal_loss=True,
)

print(results)