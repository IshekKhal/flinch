"""Stage 2: Pure-CNN (SVTR-Tiny style) static-batch CTC line OCR (v7 + v8)."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn

from models.ocr_vocab import (
    OCR_V7_CHAR_TO_IDX,
    OCR_V7_CHARS,
    OCR_V7_NUM_CLASSES,
    OCR_V8_CHAR_TO_IDX,
    OCR_V8_CHARS,
    OCR_V8_NUM_CLASSES,
    ctc_greedy_decode_vocab,
    encode_ocr_v8_target,
)

# Backward-compatible Stage 2 v7 defaults
CHARSET = OCR_V7_CHARS
NUM_CLASSES = OCR_V7_NUM_CLASSES  # 97
CHAR_TO_IDX = OCR_V7_CHAR_TO_IDX
CROP_H, CROP_W = 32, 192
OCR_V8_CROP_H, OCR_V8_CROP_W = 32, 320


def encode_ocr_target(text: str, vocab: str = "v7") -> list[int]:
    if vocab == "v8":
        return encode_ocr_v8_target(text)
    return [CHAR_TO_IDX.get(c, len(CHARSET)) for c in text]


def ctc_greedy_decode(logits: np.ndarray, charset: str | None = None) -> list[str]:
    """Decode [B, T, C] logits with greedy CTC collapse (auto-selects v7/v8 charset if omitted)."""
    if charset is None:
        c_dim = logits.shape[-1]
        if c_dim == OCR_V8_NUM_CLASSES:
            charset = OCR_V8_CHARS
        elif c_dim == OCR_V7_NUM_CLASSES:
            charset = OCR_V7_CHARS
        else:
            charset = OCR_V7_CHARS
    return ctc_greedy_decode_vocab(logits, charset)


def prepare_line_crop(
    bgr_or_gray: np.ndarray,
    box: tuple[int, int, int, int],
    crop_w: int = CROP_W,
    crop_h: int = CROP_H,
    pad_x: int = 0,
    upscale_interp: int | None = None,
) -> np.ndarray:
    """Crop box (with optional horizontal pad_x), aspect-preserve resize to height crop_h, right-pad to crop_w."""
    ih, iw = bgr_or_gray.shape[:2]
    x, y, w, h = box
    x0 = max(0, x - pad_x)
    y0 = max(0, y)
    x1 = min(iw, x + w + pad_x)
    y1 = min(ih, y + h)
    crop = bgr_or_gray[y0:y1, x0:x1]
    if crop.size == 0:
        return np.zeros((1, crop_h, crop_w), dtype=np.float32)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ch, cw = gray.shape[:2]
    new_w = max(1, min(crop_w, round(cw * crop_h / max(ch, 1))))
    if ch > crop_h:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_LINEAR if upscale_interp is None else upscale_interp
    resized = cv2.resize(gray, (new_w, crop_h), interpolation=interp)

    bg_val = int(np.median(resized[:, -1]))
    canvas = np.full((crop_h, crop_w), bg_val, dtype=np.uint8)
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
    """Pure-CNN Stage 2 OCR: [B, 1, 32, W] -> [B, W/4, num_classes] CTC logits."""

    def __init__(
        self,
        dim: int = 192,
        num_classes: int = NUM_CLASSES,
        block_kernels: tuple[int, ...] = (7, 7, 5, 5),
        expand: int = 512,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, stride=(2, 2), padding=1, bias=False),     # 16 x W/2
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            DSBlock2d(48, 96, stride=(2, 2)),                                          # 8 x W/4
            DSBlock2d(96, 160, stride=(2, 1)),                                         # 4 x W/4
            DSBlock2d(160, dim, stride=(2, 1)),                                        # 2 x W/4
            nn.Conv2d(dim, dim, kernel_size=(2, 1), stride=1, padding=0, bias=False),  # 1 x W/4
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[ResDS1dBlock(dim=dim, expand=expand, kernel_size=k) for k in block_kernels]
        )
        self.head = nn.Conv2d(dim, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)                   # [B, dim, 1, W/4]
        seq = self.blocks(feat)               # [B, dim, 1, W/4]
        logits = self.head(seq).squeeze(2)    # [B, C, W/4]
        return logits.permute(0, 2, 1)        # [B, W/4, C]


def init_ocr_v8_from_v7(model_v8: PackedLineOCR, v7_state_dict: dict[str, torch.Tensor]) -> dict[str, int]:
    """Transfer matching stem/blocks weights and ASCII-95 + blank + bullet head rows from ocr_v7."""
    own = model_v8.state_dict()
    copied = 0
    for k, v in v7_state_dict.items():
        if k.startswith("head."):
            continue
        if k in own and own[k].shape == v.shape:
            own[k].copy_(v)
            copied += 1

    # Zero-init bn2 weight of any newly added blocks (> 3) so initial network equals v7 backbone identity.
    zero_blocks = 0
    for idx in range(4, len(model_v8.blocks)):
        key = f"blocks.{idx}.bn2.weight"
        if key in own:
            own[key].zero_()
            zero_blocks += 1

    # Copy CTC blank (0), printable ASCII 32..126 (1..95), and bullet '•' (96 -> OCR_V8_CHAR_TO_IDX['•'])
    if "head.weight" in v7_state_dict and "head.bias" in v7_state_dict:
        hw_v7 = v7_state_dict["head.weight"]
        hb_v7 = v7_state_dict["head.bias"]
        own["head.weight"][:96].copy_(hw_v7[:96])
        own["head.bias"][:96].copy_(hb_v7[:96])
        bullet_idx = OCR_V8_CHAR_TO_IDX["•"]
        own["head.weight"][bullet_idx].copy_(hw_v7[96])
        own["head.bias"][bullet_idx].copy_(hb_v7[96])
        copied += 2

    model_v8.load_state_dict(own)
    return {"copied_tensors": copied, "zero_init_extra_blocks": zero_blocks}
