"""Precision, recall, mAP@0.5 and mAP@0.5:0.95."""
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from core.iou import box_iou, xywh2xyxy
from core.nms import non_max_suppression
from dataset import YoloDataset, collate
from utils import get_device, load_model

IOUS = np.linspace(0.5, 0.95, 10)


def match(det, gt_boxes, gt_cls):
    """Boolean (n_det, 10): is each detection a true positive at each IoU level."""
    correct = np.zeros((len(det), len(IOUS)), bool)
    if len(det) == 0 or len(gt_boxes) == 0:
        return correct
    iou = box_iou(det[:, :4], gt_boxes)
    iou[det[:, 5:6] != gt_cls[None, :]] = 0
    iou = iou.numpy()
    for k, thr in enumerate(IOUS):
        used = set()
        for d in range(len(det)):                  # already sorted by confidence
            for g in np.argsort(-iou[d]):
                if iou[d, g] < thr:
                    break
                if g not in used:
                    used.add(g)
                    correct[d, k] = True
                    break
    return correct


def average_precision(recall, precision):
    r = np.concatenate(([0.0], recall, [1.0]))
    p = np.concatenate(([1.0], precision, [0.0]))
    p = np.maximum.accumulate(p[::-1])[::-1]
    x = np.linspace(0, 1, 101)
    y = np.interp(x, r, p)
    return float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum())


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tp, conf, pcls, tcls = [], [], [], []
    for imgs, targets in loader:
        pred = model.head.decode(model(imgs.to(device)))
        for i, det in enumerate(non_max_suppression(pred, C.EVAL_CONF_THRES, C.NMS_IOU)):
            t = targets[targets[:, 0] == i]
            tp.append(match(det, xywh2xyxy(t[:, 2:6] * C.IMG_SIZE), t[:, 1]))
            conf.append(det[:, 4].numpy())
            pcls.append(det[:, 5].numpy())
            tcls.append(t[:, 1].numpy())
    tp, conf = np.concatenate(tp), np.concatenate(conf)
    pcls, tcls = np.concatenate(pcls), np.concatenate(tcls)

    stats = {}
    for c in np.unique(tcls):
        m = pcls == c
        order = np.argsort(-conf[m])
        t = tp[m][order]
        n_gt = int((tcls == c).sum())
        cum = t.cumsum(0)
        recall = cum / n_gt
        precision = cum / np.arange(1, len(t) + 1)[:, None]
        ap = [average_precision(recall[:, k], precision[:, k]) for k in range(len(IOUS))] if len(t) else [0.0] * 10
        # precision / recall reported at the inference confidence threshold
        n = int((conf[m] > C.CONF_THRES).sum())
        hits = int(t[:n, 0].sum())
        stats[int(c)] = (hits / n if n else 0.0, hits / n_gt, ap[0], float(np.mean(ap)))
    mean = np.mean(list(stats.values()), axis=0)
    return {"precision": float(mean[0]), "recall": float(mean[1]),
            "map50": float(mean[2]), "map": float(mean[3]), "per_class": stats}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=f"{C.WEIGHTS_DIR}/neod_best.pt")
    ap.add_argument("--split", default="val")
    args = ap.parse_args()
    device = get_device()
    model, names = load_model(args.weights, device)
    C.CLASS_NAMES = names
    loader = DataLoader(YoloDataset(args.split), C.BATCH_SIZE, num_workers=C.WORKERS, collate_fn=collate)
    res = evaluate(model, loader, device)
    print(f"{'class':<20}{'P':>8}{'R':>8}{'mAP50':>8}{'mAP':>8}")
    for c, v in res["per_class"].items():
        print(f"{names[c]:<20}" + "".join(f"{x:8.3f}" for x in v))
    print(f"{'ALL':<20}" + "".join(f"{res[k]:8.3f}" for k in ("precision", "recall", "map50", "map")))
