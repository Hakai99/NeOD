"""CNN feature extractor. Returns features at strides 8, 16 and 32."""
import torch.nn as nn


class ConvBlock(nn.Sequential):
    def __init__(self, c_in, c_out, k=3, s=1):
        super().__init__(
            nn.Conv2d(c_in, c_out, k, s, k // 2, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(ConvBlock(c, c // 2, 1), ConvBlock(c // 2, c, 3))

    def forward(self, x):
        return x + self.body(x)


def stage(c_in, c_out, n):
    return nn.Sequential(ConvBlock(c_in, c_out, 3, 2), *[Residual(c_out) for _ in range(n)])


class Backbone(nn.Module):
    out_channels = (128, 256, 512)

    def __init__(self):
        super().__init__()
        self.stem = ConvBlock(3, 32, 3, 2)   # 208
        self.s1 = stage(32, 64, 1)           # 104
        self.s2 = stage(64, 128, 2)          # 52
        self.s3 = stage(128, 256, 2)         # 26
        self.s4 = stage(256, 512, 1)         # 13

    def forward(self, x):
        p3 = self.s2(self.s1(self.stem(x)))
        p4 = self.s3(p3)
        p5 = self.s4(p4)
        return p3, p4, p5
