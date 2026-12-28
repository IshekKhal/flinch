"""Flinch v0.12.0 (v12b): 3-stage ONNX visual privacy detection pipeline (no PyTorch required at inference)."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from models.det_postprocess import extract_boxes, letterbox_image
from models.ocr_vocab import (
    OCR_V8_CHARS,
    OCR_V8_NUM_CLASSES,
    ctc_greedy_decode_vocab,
    encode_for_layout_v12,
)

# Stage 2 (ocr_v8_b32) defaults: 32x320 crop, 264 chars + CTC blank = 265 classes.
CHARSET = OCR_V8_CHARS
CROP_H, CROP_W = 32, 320
MAX_CHARS = 128

# v0.12.0 (v12b) defaults evaluated on full StreamBench 1.1 (Gate 19).
BOX_THRESH = 0.50
HOLD_FRAMES = 2
DET_W = 960
DET_H = 544
DET_TEXT_THRESH = 0.85
OCR_BATCH = 32
OCR_PAD_X = 2
MAX_SINGLE_AR = 10.0
OCR_STRIDE = 0.60
MAX_OCR_BOXES = 128

DEFAULT_WEIGHT_FILES = {
    "det": "det_v9.onnx",
    "ocr": "ocr_v8_b32.onnx",
    "layout": "layout_v12b.onnx",
}


def ctc_greedy_decode(logits: np.ndarray, charset: str = CHARSET) -> list[str]:
    """Decode [B, T, C] logits with greedy CTC collapse (index 0 = blank)."""
    return ctc_greedy_decode_vocab(logits, charset)


def prepare_line_crop(
    bgr_or_gray: np.ndarray,
    box: tuple[int, int, int, int],
    crop_w: int = CROP_W,
    crop_h: int = CROP_H,
    pad_x: int = OCR_PAD_X,
) -> np.ndarray:
    """Crop box, aspect-preserve resize to height 32, right-pad to 320 -> [1, 32, 320] float32."""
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
    interp = cv2.INTER_AREA if ch > crop_h else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (new_w, crop_h), interpolation=interp)

    bg_val = int(np.median(resized[:, -1]))
    canvas = np.full((crop_h, crop_w), bg_val, dtype=np.uint8)
    canvas[:, :new_w] = resized
    norm = (canvas.astype(np.float32) / 255.0 - 0.5) / 0.5
    return norm[None, :, :]


def _file_sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()[:16] if path.is_file() else "missing"


def _box_priority(box: tuple[int, int, int, int]) -> float:
    _, _, bw, bh = box
    raw_ar = bw / max(float(bh), 1.0)
    aspect = min(raw_ar, 15.0)
    # Prioritize wide single-line boxes (connection strings, widgets, magic links) under OCR caps.
    wide_boost = 4.0 if raw_ar > 6.0 else 1.0
    return float(bw * bh) * (1.0 + 0.1 * aspect) * wide_boost


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    return inter / max(1.0, float(aw * ah + bw * bh - inter))


def _subcrop_by_char_span(
    box: tuple[int, int, int, int],
    text: str,
    char_logits: np.ndarray,
    char_thresh: float = 0.45,
) -> tuple[int, int, int, int]:
    """Sub-crop horizontally when len(text) >= 16 and the predicted secret span covers 20%-75% of the line."""
    bx, by, bw, bh = box
    if len(text) < 16:
        return box
    length = min(len(text), MAX_CHARS)
    probs = 1.0 / (1.0 + np.exp(-np.clip(char_logits[:length], -30.0, 30.0)))
    active = np.flatnonzero(probs >= char_thresh)
    if len(active) < 2:
        return box

    best_s, best_e = int(active[0]), int(active[-1]) + 1
    span_frac = (best_e - best_s) / float(length)
    if span_frac < 0.20 or span_frac > 0.75:
        return box

    sub_x0 = bx + int(np.floor((best_s / float(length)) * bw)) - 4
    sub_x1 = bx + int(np.ceil((best_e / float(length)) * bw)) + 4
    sub_x0 = max(bx, sub_x0)
    sub_x1 = min(bx + bw, sub_x1)
    if sub_x1 - sub_x0 >= 6:
        return (sub_x0, by, sub_x1 - sub_x0, bh)
    return box


def _split_intercom_block(box: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    """Split tall stacked panels (bh >= 40, bw/bh < 1.8) into single-row strips."""
    bx, by, bw, bh = box
    if bh < 40 or bh <= 0 or (bw / float(bh)) >= 1.8:
        return [box]
    n_rows = max(2, min(4, bh // 18))
    strips: list[tuple[int, int, int, int]] = []
    for r in range(n_rows):
        y0 = by + int(round(r * bh / float(n_rows)))
        y1 = by + int(round((r + 1) * bh / float(n_rows)))
        sy0 = max(by, y0 - 1)
        sy1 = min(by + bh, y1 + 1)
        sh = sy1 - sy0
        if sh >= 4:
            strips.append((bx, sy0, bw, sh))
    return strips if strips else [box]


def _split_wide_box(
    box: tuple[int, int, int, int],
    max_single_ar: float = MAX_SINGLE_AR,
    stride_frac: float = OCR_STRIDE,
) -> list[tuple[int, int, int, int]]:
    """Split wide single-line boxes (bw/bh > max_single_ar) into overlapping horizontal chunks."""
    bx, by, bw, bh = box
    if bh <= 0 or (bw / float(bh)) <= max_single_ar:
        return [box]
    chunk_w = max(int((max_single_ar - 0.5) * bh), 32)
    if bw <= chunk_w:
        return [box]
    stride = max(16, int(round(chunk_w * stride_frac)))
    chunks: list[tuple[int, int, int, int]] = []
    cx = bx
    end_x = bx + bw
    while cx < end_x:
        if cx + chunk_w >= end_x:
            last_x = max(bx, end_x - chunk_w)
            chunks.append((last_x, by, min(chunk_w, end_x - last_x), bh))
            break
        chunks.append((cx, by, chunk_w, bh))
        cx += stride
    return chunks


def _stitch_chunk_texts(parts: list[str]) -> str:
    """Stitch decoded OCR strings from overlapping horizontal chunks back into one line."""
    clean = [p for p in parts if p]
    if not clean:
        return ""
    acc = clean[0]
    for nxt in clean[1:]:
        max_k = min(len(acc), len(nxt))
        overlap = 0
        for k in range(max_k, 1, -1):
            if acc.endswith(nxt[:k]):
                overlap = k
                break
        if overlap:
            acc = acc + nxt[overlap:]
            continue
        merged = False
        max_fk = min(12, len(acc), len(nxt))
        for k in range(max_fk, 3, -1):
            if sum(1 for a_c, b_c in zip(acc[-k:], nxt[:k]) if a_c != b_c) <= 1:
                acc = acc + nxt[k:]
                merged = True
                break
        if not merged and len(acc) >= 6 and len(nxt) >= 6:
            for k in range(min(len(acc), len(nxt) - 1), 3, -1):
                if acc.endswith(nxt[1:1 + k]):
                    acc = acc + nxt[1 + k:]
                    merged = True
                    break
            if not merged:
                for k in range(min(len(acc) - 1, len(nxt)), 3, -1):
                    if acc[:-1].endswith(nxt[:k]):
                        acc = acc[:-1] + nxt[k:]
                        merged = True
                        break
        if not merged:
            sep = "" if (acc.endswith(" ") or nxt.startswith(" ")) else " "
            acc = acc + sep + nxt
    return acc


def apply_redaction(
    frame: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    mode: str = "black",
) -> np.ndarray:
    """Return a copy of frame with (x, y, w, h) boxes redacted."""
    out = frame.copy()
    ih, iw = out.shape[:2]
    for x, y, w, h in boxes:
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(iw, int(x + w))
        y1 = min(ih, int(y + h))
        if x1 <= x0 or y1 <= y0:
            continue
        if mode == "black":
            out[y0:y1, x0:x1] = (16, 16, 16)
        elif mode == "blur":
            roi = out[y0:y1, x0:x1]
            k = max(15, (min(x1 - x0, y1 - y0) // 2) | 1)
            out[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
        elif mode == "pixelate":
            roi = out[y0:y1, x0:x1]
            rw, rh = x1 - x0, y1 - y0
            small = cv2.resize(roi, (max(1, rw // 10), max(1, rh // 10)), interpolation=cv2.INTER_LINEAR)
            out[y0:y1, x0:x1] = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
        elif mode == "box":
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 80, 255), 2)
        else:
            raise ValueError(f"Unknown redaction mode: {mode!r}")
    return out


class FlinchPipeline:
    """Stateful 3-stage ONNX visual privacy detector returning (x, y, w, h) pixel boxes."""

    def __init__(
        self,
        det_path: Path | str = Path("checkpoints") / DEFAULT_WEIGHT_FILES["det"],
        ocr_path: Path | str = Path("checkpoints") / DEFAULT_WEIGHT_FILES["ocr"],
        layout_path: Path | str = Path("checkpoints") / DEFAULT_WEIGHT_FILES["layout"],
        threshold: float = BOX_THRESH,
        hold_frames: int = HOLD_FRAMES,
        det_w: int = DET_W,
        det_h: int = DET_H,
        det_text_thresh: float = DET_TEXT_THRESH,
        ocr_pad_x: int = OCR_PAD_X,
        max_single_ar: float = MAX_SINGLE_AR,
        ocr_stride: float = OCR_STRIDE,
        device: str = "auto",
    ) -> None:
        det_path = Path(det_path)
        ocr_path = Path(ocr_path)
        layout_path = Path(layout_path)
        for p in (det_path, ocr_path, layout_path):
            if not p.is_file():
                raise FileNotFoundError(
                    f"Missing weight file: {p}. Run `python scripts/download_weights.py` to fetch v0.12.0 (v12b) ONNX weights."
                )

        self.threshold = float(threshold)
        self.hold_frames = int(hold_frames)
        self.det_w = int(det_w)
        self.det_h = int(det_h)
        self.det_text_thresh = float(det_text_thresh)
        self.ocr_pad_x = int(ocr_pad_x)
        self.max_single_ar = float(max_single_ar)
        self.ocr_stride = float(ocr_stride)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        avail = ort.get_available_providers()
        if device == "cpu":
            det_ocr_providers = ["CPUExecutionProvider"]
        elif device == "auto":
            det_ocr_providers = (
                ["CoreMLExecutionProvider", "CPUExecutionProvider"]
                if "CoreMLExecutionProvider" in avail
                else ["CPUExecutionProvider"]
            )
        else:
            raise ValueError(f"Unsupported device: {device!r} (expected 'auto' or 'cpu')")

        self.det_sess = ort.InferenceSession(str(det_path), sess_options=opts, providers=det_ocr_providers)
        self.ocr_sess = ort.InferenceSession(str(ocr_path), sess_options=opts, providers=det_ocr_providers)
        # Stage 3 runs on CPU EP to avoid dynamic-N recompilation overhead on CoreML.
        self.layout_sess = ort.InferenceSession(
            str(layout_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

        ocr_in_shape = self.ocr_sess.get_inputs()[0].shape
        ocr_out_shape = self.ocr_sess.get_outputs()[0].shape
        self.ocr_crop_w = int(ocr_in_shape[3]) if isinstance(ocr_in_shape[3], int) else CROP_W
        self.ocr_num_classes = int(ocr_out_shape[2]) if isinstance(ocr_out_shape[2], int) else OCR_V8_NUM_CLASSES
        self.ocr_charset = OCR_V8_CHARS if self.ocr_num_classes == OCR_V8_NUM_CLASSES else CHARSET

        self.metadata = {
            "version": "0.12.0",
            "model_revision": "v12b",
            "threshold": self.threshold,
            "max_chars": MAX_CHARS,
            "hold_frames": self.hold_frames,
            "det_w": self.det_w,
            "det_h": self.det_h,
            "det_text_thresh": self.det_text_thresh,
            "ocr_batch": OCR_BATCH,
            "ocr_crop_w": self.ocr_crop_w,
            "ocr_num_classes": self.ocr_num_classes,
            "ocr_pad_x": self.ocr_pad_x,
            "ocr_stride": self.ocr_stride,
            "max_single_ar": self.max_single_ar,
            "max_ocr_boxes": MAX_OCR_BOXES,
            "det_sha": _file_sha(det_path),
            "ocr_sha": _file_sha(ocr_path),
            "layout_sha": _file_sha(layout_path),
            "det_provider": self.det_sess.get_providers()[0],
            "ocr_provider": self.ocr_sess.get_providers()[0],
            "layout_provider": self.layout_sess.get_providers()[0],
        }
        self._w = 0
        self._h = 0
        self._prev_thumb: np.ndarray | None = None
        self._cached_boxes: list[tuple[int, int, int, int]] = []
        self._hold_boxes: list[tuple[tuple[int, int, int, int], int]] = []
        self._box_cache: list[tuple[int, int, int, int, np.ndarray, str]] = []
        self._ocr_pad_buf = np.zeros((OCR_BATCH, 1, CROP_H, self.ocr_crop_w), dtype=np.float32)

    def reset(self, width: int = 0, height: int = 0) -> None:
        self._w = int(width)
        self._h = int(height)
        self._prev_thumb = None
        self._cached_boxes = []
        self._hold_boxes = []
        self._box_cache = []

    def _pad_box(self, x: int, y: int, w: int, h: int, px: int = 6, py: int = 3) -> tuple[int, int, int, int]:
        x0 = max(0, x - px)
        y0 = max(0, y - py)
        x1 = min(self._w, x + w + px)
        y1 = min(self._h, y + h + py)
        return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))

    def _lookup_box_cache(self, bx: int, by: int, bw: int, bh: int, patch: np.ndarray) -> str | None:
        for cx, cy, cw, ch, c_patch, c_text in self._box_cache:
            if abs(bx - cx) <= 2 and abs(by - cy) <= 2 and abs(bw - cw) <= 2 and abs(bh - ch) <= 2:
                if float(cv2.absdiff(patch, c_patch).mean()) < 1.5:
                    return c_text
        return None

    def _run_ocr_fixed_batches(self, gray: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[str]:
        texts: list[str] = []
        for start in range(0, len(boxes), OCR_BATCH):
            chunk = boxes[start:start + OCR_BATCH]
            self._ocr_pad_buf.fill(0.0)
            for idx, box in enumerate(chunk):
                self._ocr_pad_buf[idx] = prepare_line_crop(
                    gray,
                    box,
                    crop_w=self.ocr_crop_w,
                    crop_h=CROP_H,
                    pad_x=self.ocr_pad_x,
                )
            logits = self.ocr_sess.run(None, {"crops": self._ocr_pad_buf})[0]
            texts.extend(ctc_greedy_decode(logits[:len(chunk)], charset=self.ocr_charset))
        return texts

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect sensitive text and QR boxes in a BGR uint8 frame."""
        h, w = frame.shape[:2]
        self._w, self._h = w, h

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        if self._prev_thumb is not None:
            diff = cv2.absdiff(thumb, self._prev_thumb)
            if int(diff.max()) <= 1:
                return self._cached_boxes

        det_bgr, det_scale, det_pad_x, det_pad_y = letterbox_image(frame, self.det_w, self.det_h)
        det_in = np.transpose(det_bgr.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        det_logits = self.det_sess.run(None, {"image": det_in})[0][0]
        text_boxes, qr_boxes = extract_boxes(
            det_logits,
            w,
            h,
            text_thresh=self.det_text_thresh,
            scale=det_scale,
            pad_x=det_pad_x,
            pad_y=det_pad_y,
            in_w=self.det_w,
            in_h=self.det_h,
        )

        curr_boxes: list[tuple[int, int, int, int]] = [self._pad_box(*b, px=6, py=3) for b in qr_boxes]

        new_cache: list[tuple[int, int, int, int, np.ndarray, str]] = []
        if text_boxes:
            expanded_boxes: list[tuple[int, int, int, int]] = []
            for tb in text_boxes:
                expanded_boxes.extend(_split_intercom_block(tb))
            text_boxes = expanded_boxes
            chunk_groups = [
                _split_wide_box(tb, max_single_ar=self.max_single_ar, stride_frac=self.ocr_stride)
                for tb in text_boxes
            ]
            total_chunks = sum(len(g) for g in chunk_groups)
            if total_chunks > 128:
                order = sorted(range(len(text_boxes)), key=lambda idx: _box_priority(text_boxes[idx]), reverse=True)
                kept_indices: list[int] = []
                used = 0
                for idx in order:
                    glen = len(chunk_groups[idx])
                    if used + glen <= 128 or not kept_indices:
                        kept_indices.append(idx)
                        used += glen
                kept_indices.sort()
                text_boxes = [text_boxes[i] for i in kept_indices]
                chunk_groups = [chunk_groups[i] for i in kept_indices]

            chunk_boxes: list[tuple[int, int, int, int]] = []
            group_spans: list[tuple[int, int]] = []
            for grp in chunk_groups:
                start = len(chunk_boxes)
                chunk_boxes.extend(grp)
                group_spans.append((start, len(chunk_boxes)))
            if len(chunk_boxes) > 128:
                chunk_boxes = chunk_boxes[:128]
                group_spans = [(min(s, 128), min(e, 128)) for s, e in group_spans]

            chunk_texts: list[str] = [""] * len(chunk_boxes)
            patches: list[np.ndarray] = []
            miss_indices: list[int] = []

            for i, (bx, by, bw, bh) in enumerate(chunk_boxes):
                crop_g = gray[by:by + bh, bx:bx + bw]
                patch = cv2.resize(crop_g, (32, 8), interpolation=cv2.INTER_AREA)
                patches.append(patch)
                cached_txt = self._lookup_box_cache(bx, by, bw, bh, patch)
                if cached_txt is not None:
                    chunk_texts[i] = cached_txt
                else:
                    miss_indices.append(i)

            if miss_indices:
                if len(miss_indices) > MAX_OCR_BOXES:
                    miss_indices.sort(key=lambda idx: _box_priority(chunk_boxes[idx]), reverse=True)
                    miss_indices = miss_indices[:MAX_OCR_BOXES]
                miss_boxes = [chunk_boxes[i] for i in miss_indices]
                ocr_texts = self._run_ocr_fixed_batches(gray, miss_boxes)
                for idx, txt in zip(miss_indices, ocr_texts):
                    chunk_texts[idx] = txt

            for i, (bx, by, bw, bh) in enumerate(chunk_boxes):
                new_cache.append((bx, by, bw, bh, patches[i], chunk_texts[i]))

            texts = [_stitch_chunk_texts(chunk_texts[s:e]) for s, e in group_spans]

            n = len(text_boxes)
            char_ids = np.array([encode_for_layout_v12(t) for t in texts], dtype=np.int64)
            geom = np.zeros((n, 6), dtype=np.float32)
            wf, hf = float(max(1, w)), float(max(1, h))
            for i, (bx, by, bw, bh) in enumerate(text_boxes):
                aspect = min(bw / max(float(bh), 1.0), 20.0) / 20.0
                geom[i] = [bx / wf, by / hf, bw / wf, bh / hf, aspect, 0.0]

            box_logits, char_logits = self.layout_sess.run(None, {"char_ids": char_ids, "geom": geom})
            box_probs = 1.0 / (1.0 + np.exp(-np.clip(box_logits, -30.0, 30.0)))
            for i, (box, prob) in enumerate(zip(text_boxes, box_probs)):
                if float(prob) >= self.threshold:
                    sub = _subcrop_by_char_span(box, texts[i], char_logits[i])
                    curr_boxes.append(self._pad_box(*sub, px=6, py=3))

        out_boxes = list(curr_boxes)
        next_hold: list[tuple[tuple[int, int, int, int], int]] = [(cb, self.hold_frames) for cb in curr_boxes]
        for hb, ttl in self._hold_boxes:
            if not any(_box_iou(hb, cb) >= 0.45 for cb in curr_boxes):
                out_boxes.append(self._pad_box(*hb, px=0, py=0))
                if ttl > 1:
                    next_hold.append((hb, ttl - 1))

        self._box_cache = new_cache
        self._prev_thumb = thumb
        self._hold_boxes = next_hold
        self._cached_boxes = list(curr_boxes)
        return out_boxes

    def close(self) -> None:
        self.reset()
