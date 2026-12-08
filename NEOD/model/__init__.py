import torch.nn as nn

from .backbone import Backbone
from .neck import Neck
from .detection_head import DetectionHead


class NEOD(nn.Module):
    def __init__(self, num_classes, anchors, strides):
        super().__init__()
        self.backbone = Backbone()
        self.neck = Neck(self.backbone.out_channels)
        self.head = DetectionHead(self.neck.out_channels, num_classes, anchors, strides)

    def forward(self, x):
        return self.head(self.neck(self.backbone(x)))
