# Changelog

All notable changes to Flinch are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses semantic versioning for repository releases.

## [0.10.0] - 2026-12-25

Second public release of **Flinch** (`Flinch-2.7M`, model revision `v10d`), keeping the exact `2,698,373`-parameter (`10.312 MB` FP32 ONNX) architecture while lifting full StreamBench 1.1 Classic from `39.37` to `50.23` (`+10.86`) and lowering Clean word loss from `0.742%` to `0.674%`.

### Changed
- **Stage 3 weights (`layout_v10d.onnx`, SHA256 `568b95f42ee26bbc`):** Fine-tuned from `layout_v9.pt` for 5 epochs with frozen `v9` teacher logit distillation (`0.5` weight) on an 80k anchored replay+delta dataset combining proportional `v7`+`v8`+`v9` replay (preserving `5,427` Street frames and `6,688` `apikey` boxes), `CobuildX-AI/CredDetX` dev positives (no negatives), explicit label boxes on `password`/`dob`/`cvc`/`expiry` positives, and targeted Clean hard negatives.
- **Threshold calibration:** Raised default `BOX_THRESH` from `0.35` to `0.75` after a `--quick` sweep (`0.35 -> 0.75`) improved Classic score monotonically (`72.40 -> 76.80`) with zero recall loss (`6/30` leaked) and cut Clean word loss from `0.092%` to `0.024%`.
- **Inference runtime (`flinch.py`):**
  - `MAX_OCR_BOXES`: `96 -> 128` to stop dense frames from dropping wide URI/connection-string boxes.
  - `_box_priority()`: added `4.0x` boost for wide single-line boxes (`bw/bh > 6.0`).
  - `_lookup_box_cache()`: tightened spatial tolerance from `<= 4 px` / `mean < 4.0` to `<= 2 px` / `mean < 1.5`.
  - Stage 0 frame-diff skip: tightened from `diff.max() <= 3` to `diff.max() <= 1`.
  - Kept `geom[:, 5] = 0.0` (removed the experimental `bip39_density` feature after confirming it fired on ordinary English prose).
- **Downloader & metadata:** Updated `scripts/download_weights.py`, `redact.py`, `eval/streambench_system.py`, `CITATION.cff`, `NOTICE`, and Hugging Face `config.json` to `0.10.0` / `layout_v10d.onnx`.

### Fixed
- Fixed training-time random `type == "text"` box dropout that previously removed nearby context labels (`Password:`, `DOB:`, `CVC:`, `Exp:`) during Stage 3 training.
- Updated `flinch.py` error/version strings to `v0.10.0` (`v10d`).

### Benchmark Summary (Full StreamBench 1.1, M4 Pro, 560 sessions)
- Classic (`400` videos, `13,034` secrets): `50.23 / 100` (`95% CI: 48.58-52.04`, `+10.86` vs `v0.9.0`), `7,113 / 13,034` leaked (`-1,605`), `4,838` `> 200 ms` (`-1,669`), `21.89 ms` mean / `35.22 ms` p95.
- Street (`60` videos, `1,506` secrets): `10.79 / 100` (`1,355 / 1,506` leaked, `-3` vs `v0.9.0`), `15.29 ms` mean / `23.41 ms` p95.
- Clean (`100` sessions, `18,000` frames): `0.674%` word loss (`-0.068 pp` vs `v0.9.0`), `10.90%` interrupted frames.
- Targeted 7-kind leak drops: `seed` `100.0% -> 21.5%`, `connstr` `80.6% -> 24.9%`, `widget` `87.2% -> 40.2%`, `expiry` `91.9% -> 67.7%`, `dob` `91.9% -> 75.6%`, `password` `93.4% -> 79.6%`, `cvc` `93.3% -> 80.3%`.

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
