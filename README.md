<div align="center">

# Flinch

Open-weights **3.69M-parameter** (`14.15 MiB` / `14.84 MB` FP32 ONNX) 3-stage visual privacy model.<br>
Detects and redacts on-screen secrets locally with zero cloud APIs, external OCR, or LLMs.

[Quickstart](#quickstart) · [Benchmarks](#official-streambench-11-benchmarks) · [Architecture](#architecture) · [Limitations](#known-limitations-and-roadmap) · [FAQ](#faq) · [Documentation](#documentation)

[![Release](https://img.shields.io/github/v/release/IshekKhal/flinch?label=release&color=1f2937)](https://github.com/IshekKhal/flinch/releases/tag/v0.12.0)
[![Hugging Face](https://img.shields.io/badge/huggingface-ishekkhal%2Fflinch-fcd34d?logo=huggingface&logoColor=000)](https://huggingface.co/ishekkhal/flinch)
[![Size](https://img.shields.io/badge/ONNX-14.15%20MiB-374151)](https://huggingface.co/ishekkhal/flinch)
[![Params](https://img.shields.io/badge/params-3.69M-374151)](#architecture)
[![License](https://img.shields.io/badge/license-Apache--2.0-2563eb)](LICENSE)
[![CI](https://github.com/IshekKhal/flinch/actions/workflows/ci.yml/badge.svg)](https://github.com/IshekKhal/flinch/actions/workflows/ci.yml)
[![Sponsors](https://img.shields.io/badge/sponsors-IshekKhal-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/IshekKhal)

<br>

<img src="assets/hero_demo.png" alt="Side-by-side synthetic demo showing Flinch redacting dummy API keys, IBAN, QR code, and TOTP code locally while leaving normal code untouched." width="100%">

<sub>Synthetic workspace image with placeholder values. Hairline outlines mark boxes returned by <code>FlinchPipeline.detect()</code> and filled with <code>mode="black"</code>.</sub>

</div>

---

Flinch **`v0.12.0`** (`v12b`) scores **`60.23 / 100`** on the full 400-video StreamBench 1.1 Classic suite (**`+10.00`** vs `v0.10.0`, **`+20.86`** vs `v0.9.0`) and drops Clean word loss to **`0.108%`** (`6.2x` cleaner than `v0.10.0`). It runs as a 3-stage FP32 ONNX pipeline totaling `3,691,649` parameters (`14,838,748` bytes / `14.15 MiB` / `14.84 MB`). Code and weights ship under Apache 2.0.

Zero StreamBench frames, videos, annotations, or strings were used in training or synthetic data generation.

## Quickstart

Install the inference dependencies (PyTorch is not required at runtime):

```bash
pip install -r requirements.txt
```

Download the `v0.12.0` ONNX weights (`det_v9.onnx`, `ocr_v8_b32.onnx`, `layout_v12b.onnx`, plus `config.json` on Hugging Face):

```bash
# Option 1: Hugging Face CLI (huggingface_hub >= 1.0)
hf download ishekkhal/flinch --local-dir checkpoints

# Option 2: Python helper with SHA256 prefix verification (HF default)
python scripts/download_weights.py

# Option 3: GitHub Releases fallback (v0.12.0)
python scripts/download_weights.py --source github
```

Redact an image or video:

```bash
python redact.py --input screenshot.png --output redacted.png --mode black
python redact.py --input recording.mp4 --output redacted.mp4 --mode blur
```

Supported modes: `black`, `blur`, `pixelate`, `box`. Pass `--download` to fetch missing weights, `--thresh` to override the default `0.50` Stage 3 threshold, or `--device cpu` to disable CoreML on macOS.

### Python API

```python
import cv2
from flinch import FlinchPipeline, apply_redaction

pipe = FlinchPipeline()  # loads checkpoints/{det_v9,ocr_v8_b32,layout_v12b}.onnx
frame = cv2.imread("screenshot.png")
boxes = pipe.detect(frame)
redacted = apply_redaction(frame, boxes, mode="black")
cv2.imwrite("redacted.png", redacted)
pipe.close()
```

Install `requirements-models.txt` only if you want to instantiate the PyTorch `nn.Module` definitions in `models/`.

## Official StreamBench 1.1 Benchmarks

All numbers below come from the full 560-session StreamBench 1.1 suite (`400` Classic, `60` Street, `100` Clean), not `--quick`. StreamBench reports each track separately.

- **Config:** `Flinch v0.12.0` (`det_v9.onnx` `960x544` `det_text_thresh=0.85`, `ocr_v8_b32.onnx` `32x320` `max_single_ar=10.0` `ocr_stride=0.60` `ocr_pad_x=2`, `layout_v12b.onnx` `vocab=266` `BOX_THRESH=0.50`, `HOLD_FRAMES=2`, `320x180` frame diff `max <= 1`)
- **Hardware:** MacBook Pro M4 Pro (`24 GB`, macOS, ONNX Runtime CoreML EP on Stages 1 & 2, CPU EP on Stage 3)
- **Full suite runtime:** `3h 37m 01s`

| Metric | Classic (`400` videos, `13,034` secrets) | Street (`60` videos, `1,506` secrets) | Clean (`100` sessions, `18,000` frames) |
| --- | ---: | ---: | ---: |
| **Offline score (`95%` CI)** | **`60.23 / 100`** (`58.19-62.27`) | **`10.45 / 100`** (`5.93-16.48`) | — |
| **Delta vs `v0.10.0` full** | **`+10.00`** (`50.23 -> 60.23`) | `-0.34` (`10.79 -> 10.45`) | **`-0.566 pp`** (`0.674% -> 0.108%`) |
| Half-exposed leaks | `5,553 / 13,034` (`35.10%` macro leak rate) | `1,342 / 1,506` (`89.37%`) | — |
| Any-fragment leaks | `6,515 / 13,034` | `1,376 / 1,506` | — |
| Leaked `> 200 ms` | `18.95%` (vs `23.86%` in `v0.10.0`) | — | — |
| Open exposure | `5,465.3 s` (vs `7,386.4 s` in `v0.10.0`) | — | — |
| Lookalike visible | `87.10%` (`+14.83 pp` vs `v0.10.0`) | `96.87%` (`+4.92 pp`) | — |
| Text / game visible | `91.85%` text / `99.45%` game | `99.84%` game | — |
| Word loss (`covered_50_pct`) | — | — | **`0.108%`** (`0.117%` at `>=10%`) |
| Interrupted frames | — | — | `10.03%` (`21/100` sessions hit) |
| Latency (mean / p95 / max) | `26.09 / 45.26 / 398.38 ms` | `19.01 / 30.55 / 95.39 ms` | — |

**Latency note:** `v0.12.0` runs slower than `v0.10.0` (`26.09 / 45.26 ms` vs `21.89 / 35.22 ms` on Classic) because Stage 1 moved from `640x640` to `960x544` (`+27%` pixels) and Stage 2 moved from `32x192` ASCII to `32x320` multilingual crops with `max_single_ar=10.0`, `ocr_stride=0.60` chunking.

### Progression & Public Leaderboard Context (StreamBench 1.1 Classic)

| System | Classic Score | Notes |
| --- | ---: | --- |
| Blink (`Blink-4.3M`) | `75.5` | Proprietary reference model by StreamBench author |
| **Flinch (`v0.12.0`, `3.69M`)** | **`60.23`** | **Open weights (Apache 2.0), `14.15 MiB` ONNX, `0.108%` Clean word loss** |
| Flinch (`v12b`, `AR=36`, internal) | `53.76` | Prior unchunked baseline (`2.295%` Clean word loss, `browser` `20.357%`) |
| Flinch (`v11b`, internal) | `51.22` | 4-layer spatial transformer with ASCII-97 OCR (`0.231%` Clean) |
| Flinch (`v0.10.0`, `2.70M`) | `50.23` | Prior public release (`0.674%` Clean, `35.22 ms` p95) |
| Flinch (`v0.9.0`, `2.70M`) | `39.37` | Initial public release (`0.742%` Clean) |
| GLiNER2 + OCR | `35.4` | External OCR + transformer NER |
| NVIDIA GLiNER-PII + OCR | `35.2` | External OCR + GLiNER-PII |
| OpenAI Privacy Filter + OCR | `31.3` | External OCR + privacy filter |
| OCR rules | `25.9` | Regex / rule baseline |
| Microsoft Presidio + OCR | `16.1` | External OCR + Presidio |

<details>
<summary><strong>Clean Track Word Loss by Layout (`100` sessions, `18,000` frames)</strong></summary>

<br>

| Layout | `v11b` | `v12b (AR=36)` | **`v0.12.0 (AR=10, s=0.60)`** |
| --- | ---: | ---: | ---: |
| `analytics` | `0.000%` (`2/10`) | `0.127%` (`4/10`) | `0.127%` (`4/10`) |
| `assistant` | `0.142%` (`1/10`) | `0.776%` (`3/10`) | **`0.028%` (`1/10`)** |
| `browser` | `0.300%` (`1/10`) | `20.357%` (`10/10`) | **`0.015%` (`1/10`)** |
| `editor` | `0.022%` (`1/10`) | `0.434%` (`3/10`) | **`0.000%` (`0/10`)** |
| `media` | `0.095%` (`3/10`) | `0.000%` (`1/10`) | **`0.000%` (`1/10`)** |
| `scoreboard` | `0.000%` (`0/10`) | `0.000%` (`0/10`) | **`0.000%` (`0/10`)** |
| `settings` | `0.781%` (`2/10`) | `2.151%` (`5/10`) | `2.151%` (`5/10`) |
| `sheet` | `0.000%` (`0/10`) | `0.051%` (`3/10`) | `0.051%` (`3/10`) |
| `teamchat` | `2.039%` (`3/10`) | `0.572%` (`4/10`) | **`0.312%` (`4/10`)** |
| `terminal` | `0.101%` (`1/10`) | `0.254%` (`7/10`) | **`0.062%` (`2/10`)** |
| **Overall** | **`0.231%`** (`14/100`) | **`2.295%`** (`40/100`) | **`0.108%` (`21/100`)** |

</details>

<details>
<summary><strong>Classic Per-Language Leak Rate (`v11b` vs `v12b AR=36` vs `v0.12.0`)</strong></summary>

<br>

| Lang | `v11b` | `v12b (AR=36)` | **`v0.12.0`** |
| --- | ---: | ---: | ---: |
| `ar` | `432/643` (`67.2%`) | `439/643` (`68.3%`) | `428/643` (`66.6%`) |
| `de` | `308/544` (`56.6%`) | `225/544` (`41.4%`) | `220/544` (`40.4%`) |
| `en` | `3,063/6,367` (`48.1%`) | `2,476/6,367` (`38.9%`) | `2,393/6,367` (`37.6%`) |
| `es` | `355/628` (`56.5%`) | `262/628` (`41.7%`) | `260/628` (`41.4%`) |
| `fr` | `268/485` (`55.3%`) | `214/485` (`44.1%`) | `206/485` (`42.5%`) |
| `ja` | `368/537` (`68.5%`) | `281/537` (`52.3%`) | `264/537` (`49.2%`) |
| `kk` | `368/547` (`67.3%`) | `246/547` (`45.0%`) | `247/547` (`45.2%`) |
| `ko` | `385/519` (`74.2%`) | `328/519` (`63.2%`) | `320/519` (`61.7%`) |
| `pl` | `304/484` (`62.8%`) | `248/484` (`51.2%`) | `242/484` (`50.0%`) |
| `pt` | `477/743` (`64.2%`) | `288/743` (`38.8%`) | `275/743` (`37.0%`) |
| `ru` | `316/499` (`63.3%`) | `189/499` (`37.9%`) | `183/499` (`36.7%`) |
| `tr` | `426/583` (`73.1%`) | `306/583` (`52.5%`) | `273/583` (`46.8%`) |
| `zh` | `297/455` (`65.3%`) | `251/455` (`55.2%`) | `242/455` (`53.2%`) |

</details>

## Architecture

```mermaid
flowchart LR
    F["Video Frame (BGR)"] --> D0["Stage 0: Frame-Diff\n320x180 gray (max <= 1)"]
    D0 -->|unchanged| OUT["Redaction Boxes\n+ 2-frame hold"]
    D0 -->|changed| S1["Stage 1: det_v9.onnx\nBGR 960x544 -> 480x272\n(text_thresh=0.85)"]
    S1 -->|QR boxes| OUT
    S1 -->|text boxes| S2["Stage 2: ocr_v8_b32.onnx\nstatic B=32 (1x32x320)\n264 chars, AR<=10, stride 0.60"]
    S2 -->|lines + 2D geom| S3["Stage 3: layout_v12b.onnx\n4-layer 2D-spatial transformer\nvocab=266, MAX_CHARS=128"]
    S3 -->|prob >= 0.50| OUT
```

| File | Stage | Params | Bytes (`MiB` / `MB`) | SHA256 (`[:16]`) | Input -> Output | EP (macOS) |
| --- | --- | ---: | ---: | --- | --- | --- |
| `det_v9.onnx` | Text & QR detector | `824,450` | `3,311,903` (`3.16` / `3.31`) | `af76e6d5192c4c39` | `image [1,3,544,960]` BGR -> `logits [1,2,272,480]` | CoreML |
| `ocr_v8_b32.onnx` | Pure-CNN line OCR | `1,367,817` | `5,481,275` (`5.23` / `5.48`) | `be9bbbb4bb4c801d` | `crops [32,1,32,320]` -> `logits [32,80,265]` | CoreML |
| `layout_v12b.onnx` | 2D spatial transformer | `1,499,382` | `6,045,570` (`5.77` / `6.05`) | `367c0959fd850626` | `char_ids [N,128]`, `geom [N,6]` -> `box_logits [N]`, `char_logits [N,128]` | CPU |
| **Total** | **3 ONNX files** | **`3,691,649`** | **`14,838,748` (`14.15` / `14.84`)** | — | — | **Hybrid** |

Stage details:
- **Stage 0** compares `320x180` grayscale thumbnails and reuses cached boxes only when `diff.max() <= 1`. Small UI updates (2FA toasts, inline keys) still trigger detection.
- **Stage 1** (`models/detector.py`) outputs vertically shrunk text kernels on channel 0 and unshrunk QR masks on channel 1 at native 16:9 `960x544`. Distilled offline on `COCO val2017` photos with Apache 2.0 `PP-OCRv6_tiny_det` as teacher; no teacher weights or Paddle code ship here.
- **Stage 2** (`models/line_ocr.py`, `models/ocr_vocab.py`) is a pure-CNN encoder with static batch `B=32` and `265` CTC classes (`264` chars covering ASCII, Extended Latin for `de`/`fr`/`es`/`pt`/`pl`/`tr`, Cyrillic for `ru`/`kk`, and common currency/punctuation symbols, plus blank). Lines wider than `10x` height split at `0.60` stride and stitch via fuzzy suffix-prefix alignment.
- **Stage 3** (`models/layout_transformer.py`) is a 4-layer Transformer with additive 2D relative spatial attention bias (`[dx, dy, |dx|, |dy|, same_row, same_col]`) and `vocab_size=266` aligned 1:1 with `OCR_V8_CHARS`. Runs on CPU EP to avoid dynamic-`N` CoreML recompilation.

## Known Limitations and Roadmap

Flinch `v0.12.0` is a local safety net, not a 100% security guarantee. Remaining gaps on StreamBench 1.1:

- **Top Classic leaks (rate / count):** `walletkey` (`43/52`, `82.7%`), `balance` (`111/162`, `68.5%`), `code` (`391/575`, `68.0%`), `password` (`1,073/1,684`, `63.7%`), `lobby` (`163/286`, `57.0%`), `widget` (`59/117`, `50.4%`), `session` (`104/215`, `48.4%`), `name` (`430/928`, `46.3%`), `pin` (`100/220`, `45.5%`), `wifi` (`176/390`, `45.1%`).
- **Lookalike over-masking (`lookalike_visible: 87.10%`):** `publicqr` (`97.8%`), `public` (`45.2%`), `order` (`36.1%`), `coupon` (`33.7%`), `tracking` (`31.3%`), `walletaddr` (`28.7%`).
- **Clean `settings`:** `2.151%` word loss (`5/10` sessions hit); all other 9 layouts are `<= 0.312%`.
- **Non-Latin scripts not in `ocr_v8_b32`:** Arabic (`ar`, `66.6%` leak), Korean (`ko`, `61.7%`), Chinese (`zh`, `53.2%`), and Japanese (`ja`, `49.2%`) still map outside `OCR_V8_CHARS` (`<UNK>`).
- **Street (`10.45 / 100`):** Vertical handheld footage with small/angled house numbers and intercoms remains hard (`1,342/1,506` leaked).

## FAQ

**Why 3 stages instead of a VLM?**
A VLM or heavy OCR+NER stack is slow and memory-hungry for continuous screen redaction on a laptop. Splitting detection, static-batch OCR, and 2D layout classification keeps the entire pipeline at `3.69M` parameters (`14.15 MiB` FP32 ONNX).

**Does Flinch send data over the network?**
No. Once the three `.onnx` files are downloaded, inference makes zero network requests.

**Why does `det_v9.onnx` expect BGR?**
OpenCV decodes frames natively in BGR order. Training and exporting directly on normalized BGR avoids an extra channel swap on every frame.

**Can I use legacy `v0.9.0` or `v0.10.0` weights?**
Yes. `det_v8.onnx`, `ocr_v7_b32.onnx`, `layout_v9.onnx`, and `layout_v10d.onnx` remain preserved on [Hugging Face](https://huggingface.co/ishekkhal/flinch) and in the earlier [GitHub Releases](https://github.com/IshekKhal/flinch/releases).

**How does StreamBench licensing work?**
StreamBench 1.1 (`https://github.com/IgorBlink/StreamBench`) states in its `NOTICE.md` that no public license has been selected for its code, data, or artwork. This repository contains zero StreamBench code, videos, frames, or artwork. `eval/streambench_system.py` is an adapter that points at a separate local StreamBench checkout.

## Sponsoring

If Flinch helps your workflow or research, you can support ongoing development through [GitHub Sponsors](https://github.com/sponsors/IshekKhal).

## Documentation

- [CONTRIBUTING.md](CONTRIBUTING.md) — setup, synthetic issue reporting, PR checks
- [SECURITY.md](SECURITY.md) — private vulnerability reporting and scope
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) — Contributor Covenant v2.1
- [CHANGELOG.md](CHANGELOG.md) — release history (`v0.12.0`, `v0.10.0`, `v0.9.0`)
- [NOTICE](NOTICE) — third-party training attribution and StreamBench boundary
- [CITATION.cff](CITATION.cff) — machine-readable citation metadata
- [LICENSE](LICENSE) — full Apache License 2.0 text

## Acknowledgements & License

Code and weights are licensed under **Apache License 2.0** (`Copyright 2026 Abhishek Khanra`).

Offline training and runtime components (no teacher weights, datasets, or benchmark media are redistributed here):
- [PaddlePaddle/PP-OCRv6_tiny_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx) (Apache 2.0) — offline Stage 1 distillation teacher
- [COCO val2017](http://images.cocodataset.org/zips/val2017.zip) (CC-BY 4.0) — Stage 1 distillation and street compositing photos
- [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) (CC-BY 4.0) — Stage 3 PII text diversity
- [piimb/privy](https://huggingface.co/datasets/piimb/privy) (MIT) — Stage 3 developer secret patterns
- [CobuildX-AI/CredDetX](https://huggingface.co/datasets/CobuildX-AI/CredDetX) (CC-BY 4.0) — dev split positive credential examples
- [ONNX Runtime](https://onnxruntime.ai/) — local CoreML/CPU inference engine
- [StreamBench 1.1](https://github.com/IgorBlink/StreamBench) — external read-only evaluation benchmark (not bundled)
