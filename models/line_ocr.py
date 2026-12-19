"""Stage 2: Pure-CNN (SVTR-Tiny style) static-batch CTC line OCR."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn

# Index 0 = CTC blank; 1..95 = printable ASCII 32..126; 96 = bullet/unknown
CHARSET = "".join(chr(c) for c in range(32, 127)) + "•"
NUM_CLASSES = len(CHARSET) + 1  # 97
CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(CHARSET)}
CROP_H, CROP_W = 32, 192


def encode_ocr_target(text: str) -> list[int]:
    return [CHAR_TO_IDX.get(c, len(CHARSET)) for c in text]


def ctc_greedy_decode(logits: np.ndarray) -> list[str]:
    """Decode [B, T, 97] logits with greedy CTC collapse."""
    preds = logits.argmax(axis=-1)
    out: list[str] = []
    for seq in preds:
        chars: list[str] = []
        prev = 0
        for idx in seq:
            idx_int = int(idx)
            if idx_int != 0 and idx_int != prev:
                chars.append(CHARSET[idx_int - 1])
            prev = idx_int
        out.append("".join(chars))
    return out


def prepare_line_crop(bgr_or_gray: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop box, aspect-preserve resize to height 32, right-pad to 192 -> [1, 32, 192] float32."""
    ih, iw = bgr_or_gray.shape[:2]
    x, y, w, h = box
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(iw, x + w)
    y1 = min(ih, y + h)
    crop = bgr_or_gray[y0:y1, x0:x1]
    if crop.size == 0:
        return np.zeros((1, CROP_H, CROP_W), dtype=np.float32)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ch, cw = gray.shape[:2]
    new_w = max(1, min(CROP_W, round(cw * CROP_H / max(ch, 1))))
    interp = cv2.INTER_AREA if ch > CROP_H else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (new_w, CROP_H), interpolation=interp)

    bg_val = int(np.median(resized[:, -1]))
    canvas = np.full((CROP_H, CROP_W), bg_val, dtype=np.uint8)
    canvas[:, :new_w] = resized
    norm = (canvas.astype(np.float32) / 255.0 - 0.5) / 0.5
    return norm[None, :, :]


class DSBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: tuple[int, int]) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn2(self.pw(self.act(self.bn1(self.dw(x))))))


class ResDS1dBlock(nn.Module):
    """Residual depthwise-separable (1 x k) Conv2d block (100% CoreML-fusable)."""

    def __init__(self, dim: int = 192, expand: int = 512, kernel_size: int = 7) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            dim, dim, kernel_size=(1, kernel_size), padding=(0, kernel_size // 2), groups=dim, bias=False
        )
        self.bn1 = nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, expand, kernel_size=1, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.pw2 = nn.Conv2d(expand, dim, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn1(self.dw(x))
        h = self.act(self.pw1(h))
        h = self.bn2(self.pw2(h))
        return x + h


class PackedLineOCR(nn.Module):
    """Pure-CNN Stage 2 OCR: [B, 1, 32, 192] -> [B, 48, 97] CTC logits."""

    def __init__(self, dim: int = 192, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, stride=(2, 2), padding=1, bias=False),     # 16x96
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            DSBlock2d(48, 96, stride=(2, 2)),                                          # 8x48
            DSBlock2d(96, 160, stride=(2, 1)),                                         # 4x48
            DSBlock2d(160, dim, stride=(2, 1)),                                        # 2x48
            nn.Conv2d(dim, dim, kernel_size=(2, 1), stride=1, padding=0, bias=False),  # 1x48
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ResDS1dBlock(dim=dim, expand=512, kernel_size=7),
            ResDS1dBlock(dim=dim, expand=512, kernel_size=7),
            ResDS1dBlock(dim=dim, expand=512, kernel_size=5),
            ResDS1dBlock(dim=dim, expand=512, kernel_size=5),
        )
        self.head = nn.Conv2d(dim, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)                   # [B, dim, 1, 48]
        seq = self.blocks(feat)               # [B, dim, 1, 48]
        logits = self.head(seq).squeeze(2)    # [B, 97, 48]
        return logits.permute(0, 2, 1)        # [B, 48, 97]
