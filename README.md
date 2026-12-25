<div align="center">

# Flinch

Open-weights **2.70M-parameter** (`10.31 MB` FP32 ONNX) 3-stage visual privacy model.<br>
Detects and redacts on-screen secrets in real time with zero cloud APIs, external OCR, or LLMs.

[Quickstart](#quickstart) · [Benchmarks](#official-streambench-11-benchmarks) · [Architecture](#architecture) · [Limitations](#known-limitations-and-roadmap) · [FAQ](#faq) · [Documentation](#documentation)

[![Release](https://img.shields.io/github/v/release/IshekKhal/flinch?label=release&color=1f2937)](https://github.com/IshekKhal/flinch/releases/tag/v0.10.0)
[![Hugging Face](https://img.shields.io/badge/huggingface-ishekkhal%2Fflinch-fcd34d?logo=huggingface&logoColor=000)](https://huggingface.co/ishekkhal/flinch)
[![Size](https://img.shields.io/badge/ONNX-10.3%20MB-374151)](https://huggingface.co/ishekkhal/flinch)
[![Params](https://img.shields.io/badge/params-2.70M-374151)](#architecture)
[![License](https://img.shields.io/badge/license-Apache--2.0-2563eb)](LICENSE)
[![CI](https://github.com/IshekKhal/flinch/actions/workflows/ci.yml/badge.svg)](https://github.com/IshekKhal/flinch/actions/workflows/ci.yml)
[![Sponsors](https://img.shields.io/badge/sponsors-IshekKhal-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/IshekKhal)

<br>

<img src="assets/hero_demo.png" alt="Side-by-side synthetic before/after demo showing Flinch redacting dummy API keys, IBAN, QR code, and TOTP code locally on M4 Pro while leaving normal code untouched." width="100%">

<sub>100% synthetic workspace image with placeholder values. Hairline outlines mark discrete boxes returned by <code>FlinchPipeline.detect()</code> and filled with <code>mode="black"</code>.</sub>

</div>

---

Flinch **`v0.10.0`** (`v10d`) hits **`50.23 / 100`** on the full 400-video StreamBench 1.1 Classic benchmark (**`+10.86`** over `v0.9.0`'s `39.37`) while keeping the exact same `2.70M`-parameter (`10.31 MB` FP32 ONNX) architecture and **lowering Clean word loss from `0.742%` to `0.674%`**. Trained from scratch in PyTorch on a single consumer NVIDIA RTX 4060 (`8 GB` VRAM, `bf16` AMP, zero cloud GPUs). Code and weights ship under Apache 2.0.

## Quickstart

Install the minimal ONNX Runtime dependencies (no PyTorch needed for inference):

```bash
pip install -r requirements.txt
```

Download the `v0.10.0` ONNX weights (`det_v8.onnx`, `ocr_v7_b32.onnx`, `layout_v10d.onnx`, plus `config.json` on Hugging Face):

```bash
# Option 1: Hugging Face CLI (huggingface_hub >= 1.0)
hf download ishekkhal/flinch --local-dir checkpoints

# Option 2: Python helper with SHA256 prefix verification (HF default)
python scripts/download_weights.py

# Option 3: GitHub Releases fallback (v0.10.0)
python scripts/download_weights.py --source github
```

Redact an image or video from the command line:

```bash
python redact.py --input screenshot.png --output redacted.png --mode black
python redact.py --input recording.mp4 --output redacted.mp4 --mode blur
```

Supported modes: `black`, `blur`, `pixelate`, `box`. Pass `--download` to fetch missing weights, `--thresh` to override the default `0.75` Stage 3 threshold, or `--device cpu` to disable CoreML on macOS.

### Python API

```python
import cv2
from flinch import FlinchPipeline, apply_redaction

pipe = FlinchPipeline()  # loads checkpoints/{det_v8,ocr_v7_b32,layout_v10d}.onnx
frame = cv2.imread("screenshot.png")
boxes = pipe.detect(frame)
redacted = apply_redaction(frame, boxes, mode="black")
cv2.imwrite("redacted.png", redacted)
pipe.close()
```

If you want to instantiate the PyTorch `nn.Module` classes in `models/`, install `requirements-models.txt`.

## Official StreamBench 1.1 Benchmarks

All headline scores below come from the full 560-video/session suite (`400` Classic + `60` Street + `100` Clean), not `--quick`. StreamBench 1.1 scores each track separately without a combined average.

- **Config:** `Flinch v0.10.0` (`layout_v10d.onnx`, `BOX_THRESH = 0.75`, `MAX_CHARS = 128`, `MAX_OCR_BOXES = 128`, `HOLD_FRAMES = 2`, `320x180` frame diff `max <= 1`, `geom[:, 5] = 0.0`)
- **Hardware:** MacBook Pro M4 Pro (`24 GB`, macOS, ONNX Runtime CoreML EP + CPU EP)
- **Full suite runtime:** `3h 4m 25s`, zero crashes

| Metric | Classic (`400` videos, `13,034` secrets) | Street (`60` videos, `1,506` secrets) | Clean (`100` sessions, `18,000` frames) |
| --- | ---: | ---: | ---: |
| **Offline score (`95%` CI)** | **`50.23 / 100`** (`48.58-52.04`) | **`10.79 / 100`** (`8.12-14.20`) | — |
| **Delta vs `v0.9.0` full** | **`+10.86`** (`39.37 -> 50.23`) | `-0.82` (`11.61 -> 10.79`) | **`-0.068 pp`** (`0.742% -> 0.674%`) |
| Half-exposed leaks | `7,113 / 13,034` (`42.46%` leak rate, `-1,605`) | `1,355 / 1,506` (`-3`) | — |
| Any-fragment leaks | `8,017 / 13,034` (`-1,498`) | `1,399 / 1,506` (`-10`) | — |
| Leaked `> 200 ms` | `4,838` (`23.86%`, `-1,669`) | `840 / 1,506` | — |
| Open exposure | `7,386.4 s` (`-3,073.5 s`) | `1,191.2 s` | — |
| Lookalike visible | `72.27%` (`-11.25 pp`) | `91.95%` (`+1.21 pp`) | — |
| Text / game visible | `91.25%` text / `98.37%` game | `99.34%` game | — |
| Word loss (`covered_50_pct`) | — | — | **`0.674%`** |
| Interrupted frames | — | — | `10.90%` (`+1.13 pp`) |
| Latency (mean / p95 / max) | `21.89 / 35.22 / 493.44 ms` | `15.29 / 23.41 / 56.94 ms` | — |

### Classic Leaderboard Context (StreamBench 1.1)

| System | Classic Score | Notes |
| --- | ---: | --- |
| Blink (`Blink-4.3M`) | `75.5` | Proprietary reference model by StreamBench author |
| **Flinch (`v0.10.0`, `2.70M`)** | **`50.23`** | **Open weights (Apache 2.0), `10.31 MB` ONNX, `35.22 ms` p95 on M4 Pro** |
| Flinch (`v0.9.0`, `2.70M`) | `39.37` | Prior open-weights release |
| GLiNER2 + OCR | `35.4` | External OCR + transformer NER |
| NVIDIA GLiNER-PII + OCR | `35.2` | External OCR + GLiNER-PII |
| OpenAI Privacy Filter + OCR | `31.3` | External OCR + privacy filter |
| OCR rules | `25.9` | Regex / rule baseline |
| Microsoft Presidio + OCR | `16.1` | External OCR + Presidio |
| Video Redactor | `15.6` | Baseline redactor |
| OBS YTSucks + OCR | `12.0` | Baseline OBS plugin |

### `v0.9.0 -> v0.10.0` Targeted 7-Kind Leak Reductions (Classic)

| Secret Kind | `v0.9.0` Leak % | `v0.10.0` Leak % | Delta |
| --- | ---: | ---: | ---: |
| `seed` | `100.00%` (`65/65`) | **`21.54%` (`14/65`)** | **`-78.46 pp`** |
| `connstr` | `80.61%` (`133/165`) | **`24.85%` (`41/165`)** | **`-55.76 pp`** |
| `widget` | `87.18%` (`102/117`) | **`40.17%` (`47/117`)** | **`-47.01 pp`** |
| `expiry` | `91.93%` (`205/223`) | **`67.71%` (`151/223`)** | **`-24.22 pp`** |
| `dob` | `91.87%` (`113/123`) | **`75.61%` (`93/123`)** | **`-16.26 pp`** |
| `password` | `93.41%` (`1,573/1,684`) | **`79.57%` (`1,340/1,684`)** | **`-13.84 pp`** |
| `cvc` | `93.27%` (`208/223`) | **`80.27%` (`179/223`)** | **`-13.00 pp`** |

Notable non-targeted Classic gains: `magiclink` (`-26.98 pp`), `oauth` (`-25.81 pp`), `streamkey` (`-25.00 pp`), `session` (`-24.65 pp`), `geo` (`-24.59 pp`), `apikey` (`-23.39 pp`, `-105` leaks).

<details>
<summary><strong>Clean Track Word Loss by Layout (`100` sessions, `18,000` frames)</strong></summary>

<br>

| Layout | `v0.9.0` Loss % | `v0.10.0` Loss % | Delta | `v0.10.0` Int % |
| --- | ---: | ---: | ---: | ---: |
| `assistant` | `0.378%` | **`0.000%`** | `-0.378 pp` | `0.00%` |
| `editor` | `0.036%` | **`0.000%`** | `-0.036 pp` | `0.00%` |
| `scoreboard` | `0.030%` | **`0.000%`** | `-0.030 pp` | `0.00%` |
| `media` | `0.068%` | `0.104%` | `+0.036 pp` | `7.89%` |
| `terminal` | `0.291%` | `0.278%` | `-0.014 pp` | `14.94%` |
| `browser` | `0.000%` | `0.316%` | `+0.316 pp` | `20.00%` |
| `sheet` | `1.448%` | **`0.332%`** | `-1.116 pp` | `13.44%` |
| `analytics` | `0.000%` | `0.419%` | `+0.419 pp` | `2.72%` |
| `settings` | `0.645%` | `0.430%` | `-0.215 pp` | `10.00%` |
| `teamchat` | `3.289%` | `6.548%` | `+3.259 pp` | `40.00%` |
| **Overall** | **`0.742%`** | **`0.674%`** | **`-0.068 pp`** | **`10.90%`** |

</details>

<details>
<summary><strong>Iteration History (`v3a -> v0.10.0`)</strong></summary>

<br>

Early iterations (`v3a`-`v7`) were tracked on `--quick` (`30` Classic / `38` Street appearances). Full 460-video runs were executed on `v8`, `v9`, and `v10d`. Do not compare `--quick` scores directly against full-suite scores.

| Version | Key Change | Quick Classic | Quick Street | Quick Clean | Full Classic | Full Street | Full Clean | p95 Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3a` | Initial 3-stage prototype (640 frames) | `15.15` | `1.78` | `32.68%` | — | — | — | `36.9 ms` |
| `v3a5` | Stride-2 shrunk kernels + fixed `B=16` OCR | `26.18` | `2.61` | `28.45%` | — | — | — | — |
| `v4` | 48k frames + pure-CNN static `B=32` OCR | `34.36` | `0.00` | `8.47%` | — | — | — | `20.86 ms` |
| `v5` | `512x512` letterbox + 50/50 OCR generator | `33.45` | `0.00` | `7.40%` | — | — | — | `19.01 ms` (Street) |
| `v6` | `640x640` letterbox + COCO street compositor + wide chunking | `48.53` | `11.71` | `5.67%` | — | — | — | — |
| `v7` | QR filter + dense-frame anti-suppression | `48.67` | — | — | — | — | — | — |
| `v7-stitched` | Fuzzy overlap chunk stitching before Stage 3 | `61.26` | `12.35` | `2.38%` | — | — | — | — |
| `v8` | `PP-OCRv6_tiny_det` distillation + `Nemotron-PII`/`privy` | `65.79` | `20.17` | `0.010%` | `20.23` | `9.07` | `0.716%` | — |
| `v9` (`v0.9.0`) | `MAX_CHARS=128`, 80k all-38-kinds + stitch noise, `BOX_THRESH=0.35` | `72.66` | `21.02` | `0.018%` | `39.37` | `11.61` | `0.742%` | `33.66 ms` / `23.61 ms` |
| **`v10d` (`v0.10.0`)** | Anchored replay+delta, `v9` teacher distillation, `BOX_THRESH=0.75`, `MAX_OCR_BOXES=128`, `wide_boost` | **`76.80`** | `20.18` | `0.024%` | **`50.23`** | `10.79` | **`0.674%`** | **`35.22 ms` / `23.41 ms`** |

</details>

## Architecture

```mermaid
flowchart LR
    F["Video Frame (BGR)"] --> D0["Stage 0: Frame-Diff\n320x180 gray (max <= 1)"]
    D0 -->|unchanged| OUT["Redaction Boxes\n+ 2-frame hold"]
    D0 -->|changed| S1["Stage 1: det_v8.onnx\nBGR 640x640 -> 320x320\n(text kernels + QR masks)"]
    S1 -->|QR boxes| OUT
    S1 -->|text boxes| S2["Stage 2: ocr_v7_b32.onnx\nstatic B=32 (1x32x192)\n+ 22% overlap stitcher"]
    S2 -->|lines + 2D geom| S3["Stage 3: layout_v10d.onnx\nMAX_CHARS=128\nbox + char-span heads"]
    S3 -->|prob >= 0.75| OUT
```

| File | Stage | Params | Bytes (MB) | SHA256 (`[:16]`) | Input -> Output | EP (macOS) |
| --- | --- | ---: | ---: | --- | --- | --- |
| `det_v8.onnx` | Text & QR detector | `829,954` | `3,311,903` (`3.16`) | `234c0aed67a4b30e` | `image [1,3,640,640]` BGR -> `logits [1,2,320,320]` | CoreML |
| `ocr_v7_b32.onnx` | Pure-CNN line OCR | `942,401` | `3,767,332` (`3.59`) | `4ec605a1aca651b2` | `crops [32,1,32,192]` -> `logits [32,48,97]` | CoreML |
| `layout_v10d.onnx` | 2D layout transformer | `926,018` | `3,733,743` (`3.56`) | `568b95f42ee26bbc` | `char_ids [N,128]`, `geom [N,6]` -> `box_logits [N]`, `char_logits [N,128]` | CPU |
| **Total** | **3 ONNX files** | **`2,698,373`** | **`10,812,978` (`10.31`)** | — | — | **Hybrid** |

Key design details:
- **Stage 0** compares `320x180` grayscale frames and reuses cached boxes only when `diff.max() <= 1`, so small UI popups (2FA toasts, inline tokens) are never skipped.
- **Stage 1** (`models/detector.py`) outputs vertically shrunk DBNet-style text kernels on channel 0 (prevents adjacent UI lines from merging) and unshrunk QR masks on channel 1. Distilled offline on `3,429` `COCO val2017` photos with Apache 2.0 `PP-OCRv6_tiny_det` as teacher; zero teacher weights or Paddle code ship here.
- **Stage 2** (`models/line_ocr.py`) drops RNN/GRU/LSTM ops completely for a pure-CNN SVTR-Tiny-style encoder at static batch `B=32` (`0.88 ms` per 32-line batch on M4 Pro CoreML vs `91 ms` p95 for an early dynamic-batch BiGRU). Wide boxes (`w/h > 8.0`) split with `22%` overlap and stitch via fuzzy suffix-prefix alignment before Stage 3, with `MAX_OCR_BOXES = 128` and a `4.0x` priority boost for wide lines (`bw/bh > 6.0`).
- **Stage 3** (`models/layout_transformer.py`) fuses a 1D CNN `CharEncoder` (folded `BatchNorm1d`) with normalized 2D geometry (`[x/W, y/H, w/W, h/H, min(w/h, 20)/20, 0.0]`) inside a 3-layer `TransformerEncoder`. Runs on CPU EP to avoid dynamic-`N` CoreML recompilation overhead.

## Known Limitations and Roadmap

Flinch `v0.10.0` is a fast open-weights safety net, not a 100% security guarantee. Honest remaining gaps on StreamBench 1.1:

- **Top remaining Classic leaks (count):** `password` (`1,340/1,684`, `79.6%`), `address` (`855/1,497`, `57.1%`), `name` (`793/928`, `85.5%`), `mail` (`663/1,363`, `48.6%`), `ip` (`503/738`, `68.2%`), `code` (`450/575`, `78.3%`), `phone` (`450/1,088`, `41.4%`), `wifi` (`245/390`, `62.8%`), `cvc` (`179/223`, `80.3%`), `lobby` (`178/286`, `62.2%`).
- **Minor regressions vs `v0.9.0` (`> 2 pp`):** `guard` (`44.2% -> 51.6%`, `+7`), `totp` (`11.1% -> 15.9%`, `+3`), `nationalid` (`67.3% -> 71.2%`, `+2`), `qr` (`31.3% -> 33.6%`, `+3`).
- **Lookalike over-masking (`lookalike_visible`: `83.52% -> 72.27%`):** `walletaddr` (`5.6% -> 91.0%`), `isbn` (`0.9% -> 60.4%`), `coords` (`12.3% -> 52.4%`), `placeholder` (`31.5% -> 68.6%`), `seedmap` (`9.2% -> 37.9%`), `uuid` (`1.4% -> 24.0%`), `server` (`10.5% -> 28.0%`), `support` (`48.6% -> 63.3%`).
- **Clean `teamchat`:** `3.289% -> 6.548%` word loss (`40.0%` interrupted), even though `assistant`, `editor`, and `scoreboard` all dropped to `0.000%` and `sheet` dropped from `1.448%` to `0.332%`.
- **Street (`10.79 / 100`):** `ocr_v7_b32.onnx` only outputs `97` printable ASCII classes (so non-Latin scripts `ru`, `ja`, `ko`, `zh`, `kk` cannot be read yet), and `0-11 px` distant street text remains hard at `640x640` letterboxing.

Next priorities (`v10e` / `v11` targeting `60+ / 100`):
1. Hard-negative lookalike polish for `walletaddr`, `isbn`, `coords`, `placeholder`, `seedmap`, and Clean `teamchat`.
2. 4-layer 2D relative spatial bias Transformer (`~3.27M` params / `12.5 MB`) trained with `v10d` teacher distillation to pair context labels for `password`, `name`, `address`, and `mail`.
3. Non-Latin script coverage and `0-11 px` street recall.

## FAQ

**Why 3 stages instead of a VLM?**
A single VLM or large OCR+NER pipeline is too heavy and slow for continuous 30 fps screen redaction on a laptop. Splitting detection (`det_v8`), static-batch ASCII OCR (`ocr_v7_b32`), and 2D layout classification (`layout_v10d`) keeps the full pipeline at `2.70M` parameters (`10.31 MB` FP32 ONNX) and `35.22 ms` p95 on M4 Pro without GPU server costs.

**Does Flinch phone home or need internet?**
No. Once the three `.onnx` files are downloaded locally, inference makes zero network calls. Everything runs in-process through ONNX Runtime on your machine.

**Why is Street (`10.79`) lower than Classic (`50.23`)?**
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
- [CHANGELOG.md](CHANGELOG.md) — release history (`v0.10.0`, `v0.9.0`)
- [NOTICE](NOTICE) — third-party training attribution and StreamBench boundary
- [CITATION.cff](CITATION.cff) — machine-readable citation metadata
- [LICENSE](LICENSE) — full Apache License 2.0 text

## Acknowledgements & License

Code and weights are licensed under **Apache License 2.0** (`Copyright 2026 Abhishek Khanra`).

Offline training and runtime components (none of the teacher weights, datasets, or benchmark media are redistributed in this repository):
- [PaddlePaddle/PP-OCRv6_tiny_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx) (Apache 2.0) — offline Stage 1 distillation teacher only
- [COCO val2017](http://images.cocodataset.org/zips/val2017.zip) (CC-BY 4.0) — `3,429` photos for Stage 1 distillation and street compositing
- [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) (CC-BY 4.0) — Stage 3 PII training diversity (generic date/time/job-title labels excluded)
- [piimb/privy](https://huggingface.co/datasets/piimb/privy) (MIT) — Stage 3 developer log/JSON/SQL/XML/API secret patterns
- [CobuildX-AI/CredDetX](https://huggingface.co/datasets/CobuildX-AI/CredDetX) (CC-BY 4.0) — dev split positive credential/connection-string examples only (no negatives)
- [ONNX Runtime](https://onnxruntime.ai/) — local CoreML/CPU inference engine
- [StreamBench 1.1](https://github.com/IgorBlink/StreamBench) — external read-only evaluation benchmark (not bundled)
