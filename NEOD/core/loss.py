"""Detection loss = CIoU box loss + objectness BCE + class BCE."""
import torch
import torch.nn.functional as F

import config as C
from .iou import ciou
from .target import build_targets


class DetectionLoss:
    def __init__(self, head):
        self.head = head

    def __call__(self, outputs, targets):
        outputs = [o.float() for o in outputs]
        zero = outputs[0].new_zeros(())
        box, obj, cls = zero, zero, zero
        built = build_targets(targets, outputs, self.head.anchors, self.head.strides,
                              C.IMG_SIZE, C.ANCHOR_MATCH_RATIO)
        for i, (p, t) in enumerate(zip(outputs, built)):
            tobj = torch.zeros_like(p[..., 4])
            if len(t["b"]):
                idx = (t["b"], t["a"], t["gj"], t["gi"])
                ps = p[idx]
                xy = ps[:, :2].sigmoid() * 2 - 0.5
                wh = (ps[:, 2:4].sigmoid() * 2) ** 2 * t["anc"]
                iou = ciou(torch.cat((xy, wh), 1), t["box"])
                box = box + (1 - iou).mean()
                tobj[idx] = iou.detach().clamp(0).to(tobj.dtype)
                if self.head.nc > 1:
                    tcls = F.one_hot(t["cls"], self.head.nc).float()
                    cls = cls + F.binary_cross_entropy_with_logits(ps[:, 5:], tcls)
            obj = obj + F.binary_cross_entropy_with_logits(p[..., 4], tobj) * C.OBJ_BALANCE[i]

        nc_scale = self.head.nc / 80
        box = box * C.BOX_GAIN
        obj = obj * C.OBJ_GAIN
        cls = cls * C.CLS_GAIN * max(nc_scale, 0.25)
        total = (box + obj + cls) * outputs[0].shape[0]
        return total, torch.stack((box, obj, cls)).detach()
