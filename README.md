<div align="center">

# Flinch

Open-weights **2.70M-parameter** (`10.31 MB` FP32 ONNX) 3-stage visual privacy model.<br>
Detects and redacts on-screen secrets in real time with zero cloud APIs, external OCR, or LLMs.

[Quickstart](#quickstart) · [Benchmarks](#official-streambench-11-benchmarks) · [Architecture](#architecture) · [Limitations](#known-limitations-and-v10-roadmap) · [FAQ](#faq) · [Documentation](#documentation)

[![Release](https://img.shields.io/github/v/release/IshekKhal/flinch?label=release&color=1f2937)](https://github.com/IshekKhal/flinch/releases/tag/v0.9.0)
[![Hugging Face](https://img.shields.io/badge/huggingface-ishekkhal%2Fflinch-fcd34d?logo=huggingface&logoColor=000)](https://huggingface.co/ishekkhal/flinch)
[![Size](https://img.shields.io/badge/ONNX-10.3%20MB-374151)](https://huggingface.co/ishekkhal/flinch)
[![Params](https://img.shields.io/badge/params-2.70M-374151)](#architecture)
[![License](https://img.shields.io/badge/license-Apache--2.0-2563eb)](LICENSE)
[![CI](https://github.com/IshekKhal/flinch/actions/workflows/ci.yml/badge.svg)](https://github.com/IshekKhal/flinch/actions/workflows/ci.yml)
[![Sponsors](https://img.shields.io/badge/sponsors-IshekKhal-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/IshekKhal)

<br>

<img src="assets/hero_demo.png" alt="Side-by-side synthetic before/after demo showing Flinch v9 redacting dummy API keys, IBAN, QR code, and TOTP code locally in 27.8 ms on M4 Pro while leaving normal code untouched." width="100%">

<sub>100% synthetic workspace image with placeholder values. Hairline outlines mark discrete boxes returned by <code>FlinchPipeline.detect()</code> and filled with <code>mode="black"</code>.</sub>

</div>

---

Flinch (`v9`) was trained from scratch in PyTorch on a single consumer NVIDIA RTX 4060 (`8 GB` VRAM, `bf16` AMP, zero cloud GPUs). Code and weights ship under Apache 2.0.

## Quickstart

Install the minimal ONNX Runtime dependencies (no PyTorch needed for inference):

```bash
pip install -r requirements.txt
```

Download the `v9` ONNX weights (`det_v8.onnx`, `ocr_v7_b32.onnx`, `layout_v9.onnx`, plus `config.json` on Hugging Face):

```bash
# Option 1: Hugging Face CLI (huggingface_hub >= 1.0)
hf download ishekkhal/flinch --local-dir checkpoints

# Option 2: Python helper with SHA256 prefix verification (HF default)
python scripts/download_weights.py

# Option 3: GitHub Releases fallback (v0.9.0)
python scripts/download_weights.py --source github
```

Redact an image or video from the command line:

```bash
python redact.py --input screenshot.png --output redacted.png --mode black
python redact.py --input recording.mp4 --output redacted.mp4 --mode blur
```

Supported modes: `black`, `blur`, `pixelate`, `box`. Pass `--download` to fetch missing weights, `--thresh` to override the default `0.35` Stage 3 threshold, or `--device cpu` to disable CoreML on macOS.

### Python API

```python
import cv2
from flinch import FlinchPipeline, apply_redaction

pipe = FlinchPipeline()  # loads checkpoints/{det_v8,ocr_v7_b32,layout_v9}.onnx
frame = cv2.imread("screenshot.png")
boxes = pipe.detect(frame)
redacted = apply_redaction(frame, boxes, mode="black")
cv2.imwrite("redacted.png", redacted)
pipe.close()
```

If you want to instantiate the PyTorch `nn.Module` classes in `models/`, install `requirements-models.txt`.

## Official StreamBench 1.1 Benchmarks

All headline scores below come from the full 560-video/session suite (`400` Classic + `60` Street + `100` Clean), not `--quick`. StreamBench 1.1 scores each track separately without a combined average.

- **Config:** `Flinch v9` (`BOX_THRESH = 0.35`, `MAX_CHARS = 128`, `HOLD_FRAMES = 2`, `320x180` frame diff `max <= 3`)
- **Hardware:** MacBook Pro M4 Pro (`24 GB`, macOS, ONNX Runtime CoreML EP + CPU EP)
- **Full suite runtime:** `2h 58m 27s`, zero crashes

| Metric | Classic (`400` videos, `13,034` secrets) | Street (`60` videos, `1,506` secrets) | Clean (`100` sessions, `18,000` frames) |
| --- | ---: | ---: | ---: |
| **Offline score (`95%` CI)** | **`39.37 / 100`** (`38.16-41.13`) | **`11.61 / 100`** | — |
| **Delta vs `v8` full** | `+19.14` (`20.23 -> 39.37`) | `+2.54` (`9.07 -> 11.61`) | `+0.026 pp` (`0.716% -> 0.742%`) |
| Half-exposed leaks | `8,718 / 13,034` (`57.53%`, `-21.48 pp`) | `1,358 / 1,506` | — |
| Any-fragment leaks | `9,515 / 13,034` | — | — |
| Leaked `> 200 ms` | `6,507` (`39.31%`, `-23.42 pp`) | — | — |
| Lookalike visible | `83.52%` | `90.74%` | — |
| Text / game visible | `95.88%` text / `98.71%` game | — | — |
| Word loss (`covered_50_pct`) | — | — | **`0.742%`** |
| Interrupted frames | — | — | `9.77%` (`26` episodes, `22` sessions) |
| Latency (mean / p95 / max) | `21.07 / 33.66 / 292.78 ms` | `15.49 / 23.61 / 190.10 ms` | — |
| Wait shown | `98.73%` | `99.93%` | — |

### Classic Leaderboard Context (Dec 16, 2026)

| System | Classic Score | Notes |
| --- | ---: | --- |
| Blink (`Blink-4.3M`) | `75.5` | Proprietary reference model by StreamBench author |
| **Flinch (`v9`, `2.70M`)** | **`39.37`** | Open weights (Apache 2.0), `10.31 MB` ONNX, `33.66 ms` p95 on M4 Pro |
| GLiNER2 + OCR | `35.4` | External OCR + transformer NER |
| NVIDIA GLiNER-PII + OCR | `35.2` | External OCR + GLiNER-PII |
| OpenAI Privacy Filter + OCR | `31.3` | External OCR + privacy filter |
| OCR rules | `25.9` | Regex / rule baseline |
| Microsoft Presidio + OCR | `16.1` | External OCR + Presidio |
| Video Redactor | `15.6` | Baseline redactor |
| OBS YTSucks + OCR | `12.0` | Baseline OBS plugin |

<details>
<summary><strong>Clean Track Word Loss by Layout (100 sessions, 18,000 frames)</strong></summary>

<br>

| Layout | Word Loss (`covered_50_pct`) |
| --- | ---: |
| `browser` | `0.000%` |
| `analytics` | `0.000%` |
| `scoreboard` | `0.030%` |
| `editor` | `0.036%` |
| `media` | `0.068%` |
| `terminal` | `0.291%` |
| `assistant` | `0.378%` |
| `settings` | `0.645%` |
| `sheet` | `1.448%` |
| `teamchat` | `3.289%` |
| **Overall** | **`0.742%`** |

</details>

<details>
<summary><strong>Notable <code>v8 -> v9</code> Classic Per-Kind Leak Reductions (34 / 38 kinds improved)</strong></summary>

<br>

| Secret Kind | `v8` Leak % | `v9` Leak % | Delta |
| --- | ---: | ---: | ---: |
| `giftcard` | `90.77%` | `18.46%` | `-72.31 pp` |
| `privkey` | `91.09%` | `24.22%` | `-66.86 pp` |
| `webhook` | `100.00%` | `35.48%` | `-64.52 pp` |
| `magiclink` | `100.00%` | `41.27%` | `-58.73 pp` |
| `oauth` | `100.00%` | `41.94%` | `-58.06 pp` |
| `gamekey` | `67.69%` | `12.31%` | `-55.38 pp` |
| `bottoken` | `83.87%` | `30.65%` | `-53.23 pp` |
| `totp` | `63.49%` | `11.11%` | `-52.38 pp` |
| `geo` | `97.54%` | `59.84%` | `-37.70 pp` |
| `nationalid` | `98.08%` | `67.31%` | `-30.77 pp` |
| `backup` | `46.13%` | `28.17%` | `-17.96 pp` |
| `qr` | `48.44%` | `31.25%` | `-17.19 pp` |
| `iban` | `29.69%` | `18.75%` | `-10.94 pp` |

</details>

<details>
<summary><strong>Iteration History (<code>v3a -> v9</code>)</strong></summary>

<br>

Early iterations (`v3a`-`v7`) were tracked on `--quick` (`30` Classic / `38` Street appearances). Full 460-video runs were executed on `v8` and `v9`. Do not compare `--quick` scores directly against full-suite scores.

| Version | Key Change | Quick Classic | Quick Street | Quick Clean | Full Classic | Full Street | Full Clean | p95 Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3a` | Initial 3-stage prototype (640 frames) | `15.15` | `1.78` | `32.68%` | — | — | — | `36.9 ms` |
| `v3a5` | Stride-2 shrunk kernels + fixed `B=16` OCR | `26.18` | `2.61` | `28.45%` | — | — | — | — |
| `v4` | 48k frames + pure-CNN static `B=32` OCR | `34.36` | `0.00` | `8.47%` | — | — | — | `20.86 ms` |
| `v5` | `512x512` letterbox + 50/50 OCR generator | `33.45` | `0.00` | `7.40%` | — | — | — | `19.01 ms` (Street) |
| `v6` | `640x640` letterbox + COCO street compositor + wide chunking | `48.53` | `11.71` | `5.67%` | — | — | — | — |
| `v7` | QR filter + dense-frame anti-suppression | `48.67` | — | — | — | — | — | — |
| `v7-stitched` | Fuzzy overlap chunk stitching before Stage 3 | `61.26` | `12.35` | `2.38%` | — | — | — | — |
| `v8` | `PP-OCRv6_tiny_det` distillation + `Nemotron-PII`/`privy` + `"Harbor"` fix | `65.79` | `20.17` | `0.010%` | `20.23` | `9.07` | `0.716%` | — |
| **`v9`** | `MAX_CHARS=128`, 80k all-38-kinds + stitch noise, `320x180` diff `<=3`, `BOX_THRESH=0.35`, `HOLD_FRAMES=2` | `72.66` | `21.02` | `0.018%` | **`39.37`** | **`11.61`** | **`0.742%`** | `33.66 ms` (Classic) / `23.61 ms` (Street) |

</details>

## Architecture

```mermaid
flowchart LR
    F["Video Frame (BGR)"] --> D0["Stage 0: Frame-Diff\n320x180 gray (max <= 3)"]
    D0 -->|unchanged| OUT["Redaction Boxes\n+ 2-frame hold"]
    D0 -->|changed| S1["Stage 1: det_v8.onnx\nBGR 640x640 -> 320x320\n(text kernels + QR masks)"]
    S1 -->|QR boxes| OUT
    S1 -->|text boxes| S2["Stage 2: ocr_v7_b32.onnx\nstatic B=32 (1x32x192)\n+ 22% overlap stitcher"]
    S2 -->|lines + 2D geom| S3["Stage 3: layout_v9.onnx\nMAX_CHARS=128\nbox + char-span heads"]
    S3 -->|prob >= 0.35| OUT
```

| File | Stage | Params | Bytes (MB) | SHA256 (`[:16]`) | Input -> Output | EP (macOS) |
| --- | --- | ---: | ---: | --- | --- | --- |
| `det_v8.onnx` | Text & QR detector | `829,954` | `3,311,903` (`3.16`) | `234c0aed67a4b30e` | `image [1,3,640,640]` BGR -> `logits [1,2,320,320]` | CoreML |
| `ocr_v7_b32.onnx` | Pure-CNN line OCR | `942,401` | `3,767,332` (`3.59`) | `4ec605a1aca651b2` | `crops [32,1,32,192]` -> `logits [32,48,97]` | CoreML |
| `layout_v9.onnx` | 2D layout transformer | `926,018` | `3,733,743` (`3.56`) | `709ab34d247249d9` | `char_ids [N,128]`, `geom [N,6]` -> `box_logits [N]`, `char_logits [N,128]` | CPU |
| **Total** | **3 ONNX files** | **`2,698,373`** | **`10,812,978` (`10.31`)** | — | — | **Hybrid** |

Key design details:
- **Stage 0** compares `320x180` grayscale frames and reuses cached boxes only when `diff.max() <= 3`, so small UI popups (2FA toasts, inline tokens) are never skipped.
- **Stage 1** (`models/detector.py`) outputs vertically shrunk DBNet-style text kernels on channel 0 (prevents adjacent UI lines from merging) and unshrunk QR masks on channel 1. Distilled offline on `3,429` `COCO val2017` photos with Apache 2.0 `PP-OCRv6_tiny_det` as teacher; zero teacher weights or Paddle code ship here.
- **Stage 2** (`models/line_ocr.py`) drops RNN/GRU/LSTM ops completely for a pure-CNN SVTR-Tiny-style encoder at static batch `B=32` (`0.88 ms` per 32-line batch on M4 Pro CoreML vs `91 ms` p95 for an early dynamic-batch BiGRU). Wide boxes (`w/h > 8.0`) split with `22%` overlap and stitch via fuzzy suffix-prefix alignment before Stage 3.
- **Stage 3** (`models/layout_transformer.py`) fuses a 1D CNN `CharEncoder` (folded `BatchNorm1d`) with normalized 2D geometry (`[x/W, y/H, w/W, h/H, min(w/h, 20)/20, 0.0]`) inside a 3-layer `TransformerEncoder`. Runs on CPU EP to avoid dynamic-`N` CoreML recompilation overhead.

## Known Limitations and `v10` Roadmap

Flinch `v9` is a fast open-weights baseline, not a 100% security guarantee. On the full Classic suite, these are the weakest remaining secret kinds:

| Secret Kind | Leaked / Total | Leak % | Primary Cause |
| --- | ---: | ---: | --- |
| `seed` | `65 / 65` | `100.00%` | Multi-word BIP-39 mnemonics not yet modeled as grouped spans |
| `password` | `1,573 / 1,684` | `93.41%` | Context-dependent plain passwords next to form labels |
| `cvc` | `208 / 223` | `93.27%` | 3-4 digit numbers needing tight 2D `CVC`/`CVV` pairing |
| `expiry` | `205 / 223` | `91.93%` | `MM/YY` dates excluded from generic date redaction to protect Clean loss |
| `dob` | `113 / 123` | `91.87%` | Dates requiring explicit `DOB` / `Date of Birth` context |
| `widget` | `102 / 117` | `87.18%` | Stream overlay widget URLs under-represented in training |
| `connstr` | `133 / 165` | `80.61%` | Long DB URIs splitting across chunk boundaries |

`v10` priorities:
1. BIP-39 mnemonic block detection for `seed` phrases.
2. Denser multi-line form and table label pairing for `password`, `cvc`, `expiry`, and `dob`.
3. Expanded synthetic coverage for `widget` overlay URLs and database `connstr` URIs.
4. Non-Latin script coverage (`ru`, `ja`, `ko`, `zh`, `kk`) and `0-11 px` distant street text recall (`11.61 / 100` Street with the current `97`-class ASCII recognizer).

## FAQ

**Why 3 stages instead of a VLM?**
A single VLM or large OCR+NER pipeline is too heavy and slow for continuous 30 fps screen redaction on a laptop. Splitting detection (`det_v8`), static-batch ASCII OCR (`ocr_v7_b32`), and 2D layout classification (`layout_v9`) keeps the full pipeline at `2.70M` parameters (`10.31 MB` FP32 ONNX) and `33.66 ms` p95 on M4 Pro without GPU server costs.

**Does Flinch phone home or need internet?**
No. Once the three `.onnx` files are downloaded locally, inference makes zero network calls. Everything runs in-process through ONNX Runtime on your machine.

**Why is Street (`11.61`) lower than Classic (`39.37`)?**
Two reasons: `ocr_v7_b32.onnx` only outputs `97` printable ASCII classes (so non-Latin scripts such as `ru`, `ja`, `ko`, `zh`, and `kk` cannot be read yet), and `0-11 px` distant intercoms or house numbers on vertical handheld video remain hard at `640x640` letterboxing.

**Why does `det_v8.onnx` take BGR instead of RGB?**
OpenCV reads frames and videos natively in BGR channel order, and `TextQRDetector` was trained and exported directly on normalized BGR tensors (`frame / 255.0`). Keeping BGR avoids an extra per-frame channel conversion on every video frame.

**Can I embed Flinch in Rust, OBS, or a desktop app?**
Yes. All three stages are standard FP32 ONNX graphs with documented tensor names and shapes (see `config.json` on Hugging Face). Any ONNX Runtime binding (such as Rust `ort`, C++, Swift, or Python) can load them directly under Apache 2.0.

**How does StreamBench licensing work?**
StreamBench 1.1 (`https://github.com/IgorBlink/StreamBench`) states in its `NOTICE.md` that no public license has been selected for its code, data, or artwork. This repository contains zero StreamBench code, videos, frames, or artwork. `eval/streambench_system.py` is a thin adapter that you point at an independent local StreamBench checkout.

## Documentation

- [CONTRIBUTING.md](CONTRIBUTING.md) — setup, synthetic issue reporting, PR checks
- [SECURITY.md](SECURITY.md) — private vulnerability reporting and safe-disclosure rules
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) — Contributor Covenant v2.1
- [CHANGELOG.md](CHANGELOG.md) — release history (`v0.9.0`)
- [NOTICE](NOTICE) — third-party training attribution and StreamBench boundary
- [CITATION.cff](CITATION.cff) — machine-readable citation metadata
- [LICENSE](LICENSE) — full Apache License 2.0 text

## Acknowledgements & License

Code and `v9` weights are licensed under **Apache License 2.0** (`Copyright 2026 Abhishek Khanra`).

Offline training and runtime components (none of the teacher weights, datasets, or benchmark media are redistributed in this repository):
- [PaddlePaddle/PP-OCRv6_tiny_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx) (Apache 2.0) — offline Stage 1 distillation teacher only
- [COCO val2017](http://images.cocodataset.org/zips/val2017.zip) (CC-BY 4.0) — `3,429` photos for Stage 1 distillation and street compositing
- [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) (CC-BY 4.0) — Stage 3 PII training diversity (generic date/time/job-title labels excluded)
- [piimb/privy](https://huggingface.co/datasets/piimb/privy) (MIT) — Stage 3 developer log/JSON/SQL/XML/API secret patterns
- [ONNX Runtime](https://onnxruntime.ai/) — local CoreML/CPU inference engine
- [StreamBench 1.1](https://github.com/IgorBlink/StreamBench) — external read-only evaluation benchmark (not bundled)
