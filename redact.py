"""Minimal CLI to redact sensitive text and QR codes in an image or video with Flinch v0.10.0."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2

from flinch import BOX_THRESH, DEFAULT_WEIGHT_FILES, FlinchPipeline, apply_redaction

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _ensure_weights(weights_dir: Path, auto_download: bool, source: str) -> tuple[Path, Path, Path]:
    paths = (
        weights_dir / DEFAULT_WEIGHT_FILES["det"],
        weights_dir / DEFAULT_WEIGHT_FILES["ocr"],
        weights_dir / DEFAULT_WEIGHT_FILES["layout"],
    )
    if all(p.is_file() for p in paths):
        return paths
    if not auto_download:
        missing = [str(p) for p in paths if not p.is_file()]
        raise FileNotFoundError(
            f"Missing weight files: {', '.join(missing)}. Pass --download or run `python scripts/download_weights.py`."
        )
    from scripts.download_weights import download_weights

    download_weights(out_dir=weights_dir, source=source)
    return paths


def _run_image(pipe: FlinchPipeline, src: Path, dst: Path, mode: str) -> None:
    frame = cv2.imread(str(src))
    if frame is None:
        raise ValueError(f"Could not read image: {src}")
    t0 = time.perf_counter()
    boxes = pipe.detect(frame)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out = apply_redaction(frame, boxes, mode=mode)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), out):
        raise IOError(f"Could not write image: {dst}")
    print(f"[image] {src} -> {dst} | boxes={len(boxes)} | latency={elapsed_ms:.1f} ms")


def _run_video(pipe: FlinchPipeline, src: Path, dst: Path, mode: str) -> None:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {src}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pipe.reset(w, h)

    dst.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst), fourcc, fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise IOError(f"Could not open output video for writing: {dst}")

    frames = 0
    total_ms = 0.0
    total_boxes = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            boxes = pipe.detect(frame)
            total_ms += (time.perf_counter() - t0) * 1000.0
            total_boxes += len(boxes)
            writer.write(apply_redaction(frame, boxes, mode=mode))
            frames += 1
    finally:
        cap.release()
        writer.release()

    mean_ms = total_ms / max(frames, 1)
    print(f"[video] {src} -> {dst} | frames={frames} | avg_boxes={total_boxes / max(frames, 1):.2f} | mean={mean_ms:.1f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Redact secrets in an image or video using Flinch v0.10.0.")
    parser.add_argument("-i", "--input", type=Path, required=True, help="Input image or video path.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output image or video path.")
    parser.add_argument("--weights-dir", type=Path, default=Path("checkpoints"), help="Directory containing the 3 ONNX files.")
    parser.add_argument("--download", action="store_true", help="Download missing v0.10.0 weights before running.")
    parser.add_argument("--source", choices=("hf", "github"), default="hf", help="Download source when --download is set.")
    parser.add_argument("--mode", choices=("black", "blur", "pixelate", "box"), default="black", help="Redaction style.")
    parser.add_argument("--thresh", type=float, default=BOX_THRESH, help=f"Stage 3 box threshold (default: {BOX_THRESH}).")
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto", help="Execution provider mode.")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    det_p, ocr_p, layout_p = _ensure_weights(args.weights_dir, args.download, args.source)
    pipe = FlinchPipeline(
        det_path=det_p,
        ocr_path=ocr_p,
        layout_path=layout_p,
        threshold=args.thresh,
        device=args.device,
    )
    try:
        if args.input.suffix.lower() in IMAGE_EXTS:
            _run_image(pipe, args.input, args.output, args.mode)
        else:
            _run_video(pipe, args.input, args.output, args.mode)
    finally:
        pipe.close()


if __name__ == "__main__":
    main()
