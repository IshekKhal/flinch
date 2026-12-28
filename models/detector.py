"""Stage 1: Lightweight stride-2 depthwise-separable FPN for Text + QR detection."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConv(nn.Module):
    """Depthwise-separable conv block with BatchNorm + ReLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        return self.act(self.bn2(self.pw(x)))


class TextQRDetector(nn.Module):
    """Input [B, 3, H, W] BGR (e.g. 544x960 in v0.12.0) -> Output [B, 2, H/2, W/2] (text_kernel, qr_region) logits."""

    def __init__(self, fpn_ch: int = 128, hi_ch: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )  # stride 2: 256x256
        self.s1 = nn.Sequential(DSConv(32, 64, stride=2), DSConv(64, 64, stride=1))              # stride 4: 128x128
        self.s2 = nn.Sequential(DSConv(64, 128, stride=2), DSConv(128, 128), DSConv(128, 128))   # stride 8: 64x64
        self.s3 = nn.Sequential(
            DSConv(128, 256, stride=2), DSConv(256, 256), DSConv(256, 256), DSConv(256, 256)
        )                                                                                         # stride 16: 32x32
        self.s4 = nn.Sequential(DSConv(256, 384, stride=2), DSConv(384, 384), DSConv(384, 384))  # stride 32: 16x16

        self.lat4 = nn.Conv2d(384, fpn_ch, kernel_size=1, bias=False)
        self.lat3 = nn.Conv2d(256, fpn_ch, kernel_size=1, bias=False)
        self.lat2 = nn.Conv2d(128, fpn_ch, kernel_size=1, bias=False)
        self.lat1 = nn.Conv2d(64, fpn_ch, kernel_size=1, bias=False)

        self.refine_p1 = DSConv(fpn_ch, hi_ch)
        self.lat0 = nn.Conv2d(32, hi_ch, kernel_size=1, bias=False)
        self.refine_p0 = nn.Sequential(DSConv(hi_ch, hi_ch), DSConv(hi_ch, hi_ch))
        self.head = nn.Conv2d(hi_ch, 2, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c0 = self.stem(x)
        c1 = self.s1(c0)
        c2 = self.s2(c1)
        c3 = self.s3(c2)
        c4 = self.s4(c3)

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, scale_factor=2.0, mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, scale_factor=2.0, mode="nearest")
        p1 = self.lat1(c1) + F.interpolate(p2, scale_factor=2.0, mode="nearest")

        up0 = F.interpolate(self.refine_p1(p1), scale_factor=2.0, mode="nearest")
        p0 = self.refine_p0(self.lat0(c0) + up0)
        return self.head(p0)
