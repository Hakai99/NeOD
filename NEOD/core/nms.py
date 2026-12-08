"""Non-maximum suppression (pure PyTorch)."""
import torch

from .iou import box_iou, xywh2xyxy


def nms(boxes, scores, iou_thres):
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        order = rest[box_iou(boxes[i][None], boxes[rest])[0] <= iou_thres]
    return torch.stack(keep) if keep else order


def non_max_suppression(pred, conf_thres, iou_thres, max_det=300, max_candidates=1000):
    """Decoded predictions -> list (per image) of (n, 6): x1,y1,x2,y2,conf,class."""
    results = []
    for p in pred.cpu():
        p = p[p[:, 4] > conf_thres]
        if len(p) == 0:
            results.append(torch.zeros((0, 6)))
            continue
        conf, cls = (p[:, 5:] * p[:, 4:5]).max(1)
        mask = conf > conf_thres
        boxes, conf, cls = xywh2xyxy(p[mask, :4]), conf[mask], cls[mask].float()
        top = conf.argsort(descending=True)[:max_candidates]
        boxes, conf, cls = boxes[top], conf[top], cls[top]
        # Offset by class so different classes never suppress each other.
        keep = nms(boxes + cls[:, None] * 4096, conf, iou_thres)[:max_det]
        results.append(torch.cat((boxes[keep], conf[keep, None], cls[keep, None]), 1))
    return results
