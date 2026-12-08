import math

import torch


def xywh2xyxy(b):
    xy, wh = b[..., :2], b[..., 2:4]
    return torch.cat((xy - wh / 2, xy + wh / 2), -1)


def box_iou(a, b, eps=1e-7):
    """Pairwise IoU of xyxy boxes: (N,4), (M,4) -> (N,M)."""
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + eps)


def ciou(p, t, eps=1e-7):
    """Element-wise Complete IoU of cx,cy,w,h boxes."""
    a, b = xywh2xyxy(p), xywh2xyxy(t)
    inter = (torch.min(a[:, 2:], b[:, 2:]) - torch.max(a[:, :2], b[:, :2])).clamp(min=0).prod(-1)
    union = p[:, 2] * p[:, 3] + t[:, 2] * t[:, 3] - inter + eps
    iou = inter / union
    enc = torch.max(a[:, 2:], b[:, 2:]) - torch.min(a[:, :2], b[:, :2])
    diag = (enc ** 2).sum(-1) + eps
    dist = ((p[:, :2] - t[:, :2]) ** 2).sum(-1)
    v = (4 / math.pi ** 2) * (torch.atan(t[:, 2] / (t[:, 3] + eps))
                              - torch.atan(p[:, 2] / (p[:, 3] + eps))) ** 2
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)
    return iou - dist / diag - alpha * v
