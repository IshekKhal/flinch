# Changelog

All notable changes to Flinch are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses semantic versioning for repository releases.

## [0.12.0] - 2026-12-28

Third public release of **Flinch** (`Flinch-3.69M`, model revision `v12b`, Gate 19). Total size is `3,691,649` parameters (`14,838,748` bytes / `14.15 MiB` / `14.84 MB` FP32 ONNX). Classic score jumped from `50.23` (`v0.10.0`) to `60.23` (`+10.00`), and Clean word loss dropped from `0.674%` to `0.108%` (`6.2x` lower).

### Changed
- **Stage 1 (`det_v9.onnx`, `824,450` params, SHA256 `af76e6d5192c4c39`):** Switched to native 16:9 `960x544` input (`480x272` logits) with `det_text_thresh = 0.85`.
- **Stage 2 (`ocr_v8_b32.onnx`, `1,367,817` params, SHA256 `be9bbbb4bb4c801d`):** Widened crops from `32x192` to `32x320` (`[32, 80, 265]` CTC output) and expanded vocabulary from `97` ASCII classes to `265` classes (`264` characters: ASCII, Extended Latin for `de`/`fr`/`es`/`pt`/`pl`/`tr`, Cyrillic for `ru`/`kk`, and currency/punctuation symbols, plus CTC blank).
- **Stage 3 (`layout_v12b.onnx`, `1,499,382` params, SHA256 `367c0959fd850626`):** Replaced the 3-layer `v10d` transformer with a 4-layer 2D relative spatial bias transformer (`vocab_size = 266`, aligned 1:1 with `OCR_V8_CHARS`, `BOX_THRESH = 0.50`).
- **Wide-line chunking (`flinch.py`, `eval/streambench_system.py`):** Set `max_single_ar = 10.0` and `ocr_stride = 0.60` (down from `AR = 36` in the intermediate `v12b` run). This fixed long-token leaks and cut Clean `browser` word loss from `20.357%` to `0.015%`.
- **Shared vocabulary (`models/ocr_vocab.py`):** Added canonical `OCR_V8_CHARS` and `encode_for_layout_v12` helpers with zero PyTorch dependency at inference time.
- **Docs, templates, and CI:** Updated `README.md`, `SECURITY.md`, `NOTICE`, `CITATION.cff`, `CONTRIBUTING.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/`, `scripts/download_weights.py`, `redact.py`, and `.github/workflows/ci.yml` to `v0.12.0`.

### Benchmark Summary (Full StreamBench 1.1, M4 Pro, 560 sessions)
- **Classic (`400` videos, `13,034` secrets):** `60.23 / 100` (`95% CI: [58.19, 62.27]`, `+10.00` vs `v0.10.0`, `+6.47` vs `v12b AR=36`), `5,553 / 13,034` leaked (`35.10%` macro leak rate, `18.95%` `> 200 ms`, `5,465.3 s` open exposure), `LookVis 87.10%`, `TxtVis 91.85%`, `GameVis 99.45%`.
- **Latency trade-off (Classic):** `26.09 ms` mean / `45.26 ms` p95 (`398.38 ms` max), up from `21.89 / 35.22 ms` in `v0.10.0` due to `960x544` detection and `32x320` chunked OCR.
- **Street (`60` videos, `1,506` secrets):** `10.45 / 100` (`95% CI: [5.93, 16.48]`), `1,342 / 1,506` leaked (`89.37%` leak rate), `LookVis 96.87%`, `GameVis 99.84%`, `19.01 ms` mean / `30.55 ms` p95.
- **Clean (`100` sessions, `18,000` frames):** `0.108%` word loss (`covered_50_pct`, `6.2x` cleaner than `v0.10.0`'s `0.674%`, `2.1x` cleaner than `v11b`'s `0.231%`), `10.03%` interrupted frames. `editor`, `media`, and `scoreboard` all hit `0.000%`; `browser` hit `0.015%`.

## [0.10.0] - 2026-12-25

Second public release of **Flinch** (`Flinch-2.7M`, model revision `v10d`), keeping the `2,698,373`-parameter (`10.31 MiB` FP32 ONNX) architecture while lifting full StreamBench 1.1 Classic from `39.37` to `50.23` (`+10.86`) and lowering Clean word loss from `0.742%` to `0.674%`.

### Changed
- **Stage 3 weights (`layout_v10d.onnx`, SHA256 `568b95f42ee26bbc`):** Fine-tuned from `layout_v9.pt` for 5 epochs with frozen `v9` teacher logit distillation (`0.5` weight) on an 80k anchored replay+delta dataset combining proportional `v7`+`v8`+`v9` replay, `CobuildX-AI/CredDetX` dev positives (no negatives), explicit label boxes on `password`/`dob`/`cvc`/`expiry` positives, and targeted Clean hard negatives.
- **Threshold calibration:** Raised default `BOX_THRESH` from `0.35` to `0.75` after a `--quick` sweep (`0.35 -> 0.75`) improved Classic score (`72.40 -> 76.80`) with zero recall loss (`6/30` leaked) and cut Clean word loss from `0.092%` to `0.024%`.
- **Inference runtime (`flinch.py`):** Set `MAX_OCR_BOXES = 128`, added `4.0x` priority boost for wide lines (`bw/bh > 6.0`), tightened box cache tolerance (`<= 2 px`, `mean < 1.5`), tightened Stage 0 frame-diff skip (`diff.max() <= 1`), and kept `geom[:, 5] = 0.0`.
- **Downloader & metadata:** Updated `scripts/download_weights.py`, `redact.py`, `eval/streambench_system.py`, `CITATION.cff`, `NOTICE`, and Hugging Face `config.json` to `0.10.0` / `layout_v10d.onnx`.

### Fixed
- Removed training-time random `type == "text"` box dropout that previously dropped nearby context labels (`Password:`, `DOB:`, `CVC:`, `Exp:`) during Stage 3 training.

### Benchmark Summary (Full StreamBench 1.1, M4 Pro, 560 sessions)
- Classic (`400` videos, `13,034` secrets): `50.23 / 100` (`95% CI: 48.58-52.04`, `+10.86` vs `v0.9.0`), `7,113 / 13,034` leaked, `21.89 ms` mean / `35.22 ms` p95.
- Street (`60` videos, `1,506` secrets): `10.79 / 100` (`1,355 / 1,506` leaked), `15.29 ms` mean / `23.41 ms` p95.
- Clean (`100` sessions, `18,000` frames): `0.674%` word loss, `10.90%` interrupted frames.

## [0.9.0] - 2026-12-19

First public open-source release of **Flinch** (`Flinch-2.7M`, model revision `v9`).

### Added
- 3-stage FP32 ONNX weights hosted on [Hugging Face](https://huggingface.co/ishekkhal/flinch) and [GitHub Releases](https://github.com/IshekKhal/flinch/releases/tag/v0.9.0): `det_v8.onnx` (`829,954` params), `ocr_v7_b32.onnx` (`942,401` params), and `layout_v9.onnx` (`926,018` params) totaling `2,698,373` parameters (`10.31 MiB`).
- Inference runtime (`flinch.py`), image/video CLI (`redact.py`), SHA256-verifying weight downloader (`scripts/download_weights.py`), PyTorch model definitions (`models/`), and external StreamBench 1.1 adapter (`eval/streambench_system.py`).
- Community health docs, CI workflow, Apache License 2.0, and third-party attribution (`NOTICE`).

### Benchmark Summary (Full StreamBench 1.1, M4 Pro)
- Classic (`400` videos, `13,034` secrets): `39.37 / 100` (`95% CI: 38.16-41.13`), `21.07 ms` mean / `33.66 ms` p95.
- Street (`60` videos, `1,506` secrets): `11.61 / 100`, `15.49 ms` mean / `23.61 ms` p95.
- Clean (`100` sessions, `18,000` frames): `0.742%` word loss (`9.77%` interrupted frames).
