"""YOLO-style anchor head. Raw output per scale: (batch, anchors, gy, gx, 5 + classes)."""
import math

import torch
import torch.nn as nn


class DetectionHead(nn.Module):
    def __init__(self, in_channels, num_classes, anchors, strides):
        super().__init__()
        self.nc = num_classes
        self.no = 5 + num_classes
        self.na = len(anchors[0])
        self.strides = list(strides)
        self.register_buffer("anchors", torch.tensor(anchors, dtype=torch.float32))
        self.preds = nn.ModuleList(nn.Conv2d(c, self.na * self.no, 1) for c in in_channels)
        # Start with low objectness so early training is stable.
        for conv, s in zip(self.preds, self.strides):
            with torch.no_grad():
                b = conv.bias.view(self.na, -1)
                b[:, 4] += math.log(8 / (416 / s) ** 2)
                b[:, 5:] += math.log(0.6 / max(self.nc - 0.99, 0.01)) if self.nc > 1 else 0.0

    def forward(self, feats):
        out = []
        for f, conv in zip(feats, self.preds):
            p = conv(f)
            b, _, h, w = p.shape
            out.append(p.view(b, self.na, self.no, h, w).permute(0, 1, 3, 4, 2).contiguous())
        return out

    def decode(self, outputs):
        """Raw outputs -> (batch, N, 5 + classes), boxes as pixel cx, cy, w, h."""
        results = []
        for i, p in enumerate(outputs):
            b, na, h, w, no = p.shape
            gy, gx = torch.meshgrid(torch.arange(h, device=p.device),
                                    torch.arange(w, device=p.device), indexing="ij")
            grid = torch.stack((gx, gy), -1).view(1, 1, h, w, 2).float()
            s = p.float().sigmoid()
            xy = (s[..., 0:2] * 2 - 0.5 + grid) * self.strides[i]
            wh = (s[..., 2:4] * 2) ** 2 * self.anchors[i].view(1, na, 1, 1, 2)
            # With one class there is nothing to classify: confidence = objectness.
            cls = s[..., 5:] if self.nc > 1 else torch.ones_like(s[..., 5:])
            results.append(torch.cat((xy, wh, s[..., 4:5], cls), -1).view(b, -1, no))
        return torch.cat(results, 1)
