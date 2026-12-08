"""FPN + PAN neck: mixes deep (semantic) and shallow (detail) features."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import ConvBlock


def fuse(c_in, c_out):
    return nn.Sequential(ConvBlock(c_in, c_out, 1), ConvBlock(c_out, c_out, 3))


def up(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")


class Neck(nn.Module):
    out_channels = (128, 256, 512)

    def __init__(self, in_channels):
        super().__init__()
        c3, c4, c5 = in_channels
        self.lat5 = ConvBlock(c5, 256, 1)
        self.f4 = fuse(256 + c4, 256)
        self.lat4 = ConvBlock(256, 128, 1)
        self.f3 = fuse(128 + c3, 128)
        self.down3 = ConvBlock(128, 128, 3, 2)
        self.p4 = fuse(128 + 128, 256)
        self.down4 = ConvBlock(256, 256, 3, 2)
        self.p5 = fuse(256 + 256, 512)

    def forward(self, feats):
        c3, c4, c5 = feats
        t5 = self.lat5(c5)
        t4 = self.lat4(self.f4(torch.cat([up(t5), c4], 1)))
        n3 = self.f3(torch.cat([up(t4), c3], 1))
        n4 = self.p4(torch.cat([self.down3(n3), t4], 1))
        n5 = self.p5(torch.cat([self.down4(n4), t5], 1))
        return n3, n4, n5
