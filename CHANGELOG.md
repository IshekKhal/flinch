# Changelog

All notable changes to Flinch are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses semantic versioning for repository releases.

## [0.9.0] - 2026-12-19

First public open-source release of **Flinch** (`Flinch-2.7M`, model revision `v9`).

### Added
- 3-stage FP32 ONNX weights hosted on [Hugging Face](https://huggingface.co/ishekkhal/flinch) and [GitHub Releases](https://github.com/IshekKhal/flinch/releases/tag/v0.9.0): `det_v8.onnx` (`829,954` params), `ocr_v7_b32.onnx` (`942,401` params), and `layout_v9.onnx` (`926,018` params) totaling `2,698,373` parameters (`10.312 MB`).
- Inference runtime (`flinch.py`) with `320x180` frame-diff cache (`diff.max() <= 3`), wide-box `22%` overlap chunking and fuzzy stitching, char-span sub-cropping, `BOX_THRESH = 0.35`, and `HOLD_FRAMES = 2`.
- Image and video redaction CLI (`redact.py`) supporting `black`, `blur`, `pixelate`, and `box` modes.
- Weight downloader (`scripts/download_weights.py`) with SHA256 prefix verification, Hugging Face `config.json` manifest download, and GitHub Releases fallback.
- Canonical PyTorch model definitions (`models/`) and external StreamBench 1.1 adapter (`eval/streambench_system.py`, zero StreamBench code or media bundled).
- Community health docs (`SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`, `.github/` issue/PR templates) and CI workflow (`.github/workflows/ci.yml`).
- Full Apache License 2.0 (`LICENSE`) and third-party training attribution (`NOTICE`).

### Benchmark Summary (Full StreamBench 1.1, M4 Pro)
- Classic (`400` videos, `13,034` secrets): `39.37 / 100` (`95% CI: 38.16-41.13`), `21.07 ms` mean / `33.66 ms` p95.
- Street (`60` videos, `1,506` secrets): `11.61 / 100`, `15.49 ms` mean / `23.61 ms` p95.
- Clean (`100` sessions, `18,000` frames): `0.742%` word loss (`9.77%` interrupted frames).
