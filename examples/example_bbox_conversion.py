import torch

from vision_detection_utils import box_convert

boxes_xywh = torch.tensor([[10, 20, 50, 30]], dtype=torch.float32)
boxes_xyxy = box_convert(boxes_xywh, in_fmt="xywh", out_fmt="xyxy")
boxes_cxcywh = box_convert(boxes_xywh, in_fmt="xywh", out_fmt="cxcywh")

print("XYWH:", boxes_xywh)
print("XYXY:", boxes_xyxy)
print("CXCYWH:", boxes_cxcywh)