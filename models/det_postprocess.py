"""Post-processing and aspect-preserving letterbox for Stage 1 TextQRDetector."""
from __future__ import annotations

import math
import cv2
import numpy as np


def letterbox_image(
    img: np.ndarray,
    target_size: int = 640,
    target_h: int | None = None,
) -> tuple[np.ndarray, float, int, int]:
    """Scale img to fit (target_size, target_h or target_size), pad with (114, 114, 114)."""
    tw = int(target_size)
    th = int(target_size if target_h is None else target_h)
    h, w = img.shape[:2]
    scale = min(tw / float(max(w, 1)), th / float(max(h, 1)))
    new_w = max(1, min(tw, int(round(w * scale))))
    new_h = max(1, min(th, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    pad_x = (tw - new_w) // 2
    pad_y = (th - new_h) // 2
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def _logit(p: float) -> float:
    p = min(max(p, 1e-5), 1.0 - 1e-5)
    return math.log(p / (1.0 - p))


def _merge_same_line_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Merge horizontally adjacent fragments on the same line (e.g. dot/colon split IPs)."""
    if len(boxes) <= 1:
        return boxes
    cur = sorted(boxes, key=lambda b: (b[1], b[0]))
    changed = True
    while changed:
        changed = False
        used = [False] * len(cur)
        nxt: list[tuple[int, int, int, int]] = []
        for i in range(len(cur)):
            if used[i]:
                continue
            ax, ay, aw, ah = cur[i]
            used[i] = True
            # Greedily merge rightward on the same line
            merged_any = True
            while merged_any:
                merged_any = False
                best_j = -1
                best_gap = 1e9
                for j in range(len(cur)):
                    if used[j]:
                        continue
                    bx, by, bw, bh = cur[j]
                    min_h = float(min(ah, bh))
                    if min_h <= 0:
                        continue
                    ratio = ah / float(bh)
                    if ratio < 0.75 or ratio > 1.33:
                        continue
                    iy0 = max(ay, by)
                    iy1 = min(ay + ah, by + bh)
                    v_ov = max(0, iy1 - iy0) / min_h
                    if v_ov < 0.70:
                        continue
                    # Horizontal gap from right edge of left box to left edge of right box
                    if bx >= ax:
                        gap = bx - (ax + aw)
                    else:
                        gap = ax - (bx + bw)
                    if -0.35 * min_h <= gap <= 0.45 * min_h and gap < best_gap:
                        best_gap = gap
                        best_j = j
                if best_j >= 0:
                    bx, by, bw, bh = cur[best_j]
                    nx0 = min(ax, bx)
                    ny0 = min(ay, by)
                    nx1 = max(ax + aw, bx + bw)
                    ny1 = max(ay + ah, by + bh)
                    ax, ay, aw, ah = nx0, ny0, nx1 - nx0, ny1 - ny0
                    used[best_j] = True
                    merged_any = True
                    changed = True
            nxt.append((ax, ay, aw, ah))
        cur = sorted(nxt, key=lambda b: (b[1], b[0]))
    return cur


def extract_boxes(
    logits: np.ndarray,
    orig_w: int,
    orig_h: int,
    text_thresh: float = 0.45,
    qr_thresh: float = 0.45,
    max_text_boxes: int = 96,
    scale: float | None = None,
    pad_x: int = 0,
    pad_y: int = 0,
    in_size: int = 640,
    in_w: int | None = None,
    in_h: int | None = None,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """
    Convert [2, H_hm, W_hm] logits to unshrunk (text_boxes, qr_boxes) in original pixels.
    When scale is provided, unmaps from letterboxed (in_w x in_h) coordinates back to (orig_w, orig_h).
    """
    _, hm_h, hm_w = logits.shape
    eff_w = float(in_size if in_w is None else in_w)
    eff_h = float(in_size if in_h is None else in_h)
    if scale is not None:
        stride_x = eff_w / float(hm_w)
        stride_y = eff_h / float(hm_h)
        sx = stride_x / scale
        sy = stride_y / scale
        ox = -pad_x / scale
        oy = -pad_y / scale
    else:
        sx = orig_w / float(hm_w)
        sy = orig_h / float(hm_h)
        ox = 0.0
        oy = 0.0

    # Channel 0: shrunk single-line kernels (dilate horizontally 1x3 only so lines stay separate vertically)
    text_bin = (logits[0] > _logit(text_thresh)).astype(np.uint8)
    text_bin = cv2.dilate(text_bin, np.ones((1, 3), dtype=np.uint8), iterations=1)
    n_t, _, stats_t, _ = cv2.connectedComponentsWithStats(text_bin, connectivity=8)

    text_boxes: list[tuple[int, int, int, int]] = []
    for idx in range(1, n_t):
        x, y, w, h, area = stats_t[idx]
        if area < 2:
            continue
        kx = x * sx + ox
        ky = y * sy + oy
        kw = w * sx
        kh = h * sy
        # Unshrink vertically (~0.42 * kh top/bottom) and horizontally (~0.04 * kw left/right)
        pad_bx = max(3.0, 0.04 * kw)
        pad_by = max(2.0, 0.42 * kh)
        x0 = max(0, int(math.floor(kx - pad_bx)))
        y0 = max(0, int(math.floor(ky - pad_by)))
        x1 = min(orig_w, int(math.ceil(kx + kw + pad_bx)))
        y1 = min(orig_h, int(math.ceil(ky + kh + pad_by)))
        bw = x1 - x0
        bh = y1 - y0
        if bw >= 6 and bh >= 5:
            text_boxes.append((x0, y0, bw, bh))

    text_boxes = _merge_same_line_boxes(text_boxes)
    if len(text_boxes) > max_text_boxes:
        text_boxes = text_boxes[:max_text_boxes]

    # Channel 1: unshrunk QR regions (accept high-confidence small QRs >= 2.0 logit down to area >= 3 / >= 10 px)
    qr_bin = (logits[1] > _logit(qr_thresh)).astype(np.uint8)
    n_q, labels_q, stats_q, _ = cv2.connectedComponentsWithStats(qr_bin, connectivity=8)
    qr_boxes: list[tuple[int, int, int, int]] = []
    for idx in range(1, n_q):
        x, y, w, h, area = stats_q[idx]
        if area < 3:
            continue
        max_logit = float(logits[1][labels_q == idx].max())
        if area < 6 and max_logit < 2.0:
            continue
        px = max(0, int(math.floor(x * sx + ox)) - 4)
        py = max(0, int(math.floor(y * sy + oy)) - 4)
        x1 = min(orig_w, int(math.ceil((x + w) * sx + ox)) + 4)
        y1 = min(orig_h, int(math.ceil((y + h) * sy + oy)) + 4)
        if x1 - px >= 10 and y1 - py >= 10:
            qr_boxes.append((px, py, x1 - px, y1 - py))

    return text_boxes, qr_boxes
