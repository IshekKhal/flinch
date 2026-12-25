"""External StreamBench 1.1 adapter for Flinch v0.10.0 (v10d).

Point an independently installed StreamBench checkout at this file; no StreamBench
code, data, or artwork is bundled in this repository.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from flinch import BOX_THRESH, DEFAULT_WEIGHT_FILES, FlinchPipeline


class System:
    name = "flinch-v10d"

    def __init__(self, argv: list[str] | None = None) -> None:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--det", type=Path, default=Path("checkpoints") / DEFAULT_WEIGHT_FILES["det"])
        parser.add_argument("--ocr", type=Path, default=Path("checkpoints") / DEFAULT_WEIGHT_FILES["ocr"])
        parser.add_argument("--layout", type=Path, default=Path("checkpoints") / DEFAULT_WEIGHT_FILES["layout"])
        parser.add_argument("--thresh", type=float, default=BOX_THRESH)
        parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
        args, _ = parser.parse_known_args(argv or [])

        self._pipe = FlinchPipeline(
            det_path=args.det,
            ocr_path=args.ocr,
            layout_path=args.layout,
            threshold=args.thresh,
            device=args.device,
        )
        self.threshold = args.thresh
        self.metadata = dict(self._pipe.metadata)

    def reset(self, width: int, height: int, fps: int) -> None:
        del fps
        self._pipe.reset(width, height)

    def read(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        return self._pipe.detect(frame)

    def read_repeated(self, frame: np.ndarray, count: int) -> list[list[tuple[int, int, int, int]]]:
        boxes = self._pipe.detect(frame)
        return [boxes] * count

    def close(self) -> None:
        self._pipe.close()
