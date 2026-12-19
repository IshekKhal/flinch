# Flinch (`v9`, `2.70M`)

Flinch is an open-weights, 3-stage visual privacy detection model (`2,698,373` parameters, `10.31 MB` FP32 ONNX) that detects and localizes on-screen secrets in real time on consumer hardware. It runs locally without cloud APIs, external OCR engines, or LLMs. All weights and code are licensed under Apache 2.0 and trained from scratch in PyTorch on a single consumer NVIDIA RTX 4060 (`8 GB` VRAM).

## Quickstart

Install the minimal ONNX Runtime inference dependencies (no PyTorch required for inference):

```bash
pip install -r requirements.txt
```

Download the `v9` ONNX weights (`det_v8.onnx`, `ocr_v7_b32.onnx`, `layout_v9.onnx`) from Hugging Face or GitHub Releases:

```bash
# Default: Hugging Face (IshekKhal/flinch) with SHA256 prefix verification
python scripts/download_weights.py

# Alternative: GitHub Releases (v0.9.0)
python scripts/download_weights.py --source github
```

Redact an image or video:

```bash
python redact.py --input screenshot.png --output redacted.png --mode black
python redact.py --input recording.mp4 --output redacted.mp4 --mode blur
```

Supported modes: `black`, `blur`, `pixelate`, `box`. Pass `--download` to fetch missing weights automatically, `--thresh` to override the default `0.35` Stage 3 threshold, or `--device cpu` to disable CoreML on macOS.

If you want to instantiate the PyTorch model classes in `models/`, install `requirements-models.txt` as well.

## Architecture

Each frame passes through a static-frame check followed by three compact neural stages:

| Stage | Weight File | Params | Bytes (MB) | SHA256 (`[:16]`) | Input -> Output | Runtime EP (macOS) |
| --- | --- | ---: | ---: | --- | --- | --- |
| 0. Frame diff | — | — | — | — | `320x180` grayscale (`diff.max() <= 3`) | CPU |
| 1. Text & QR detector | `det_v8.onnx` | `829,954` | `3,311,903` (`3.158`) | `234c0aed67a4b30e` | `image [1,3,640,640]` BGR -> `logits [1,2,320,320]` | CoreML |
| 2. Pure-CNN line OCR | `ocr_v7_b32.onnx` | `942,401` | `3,767,332` (`3.593`) | `4ec605a1aca651b2` | `crops [32,1,32,192]` -> `logits [32,48,97]` | CoreML |
| 3. 2D layout transformer | `layout_v9.onnx` | `926,018` | `3,733,743` (`3.561`) | `709ab34d247249d9` | `char_ids [N,128]`, `geom [N,6]` -> `box_logits [N]`, `char_logits [N,128]` | CPU |
| **Total** | **3 ONNX files** | **`2,698,373`** | **`10,812,978` (`10.312`)** | — | — | **Hybrid** |

Stage details:

- **Stage 0 (frame-diff cache):** Downscales each frame to `320x180` grayscale and reuses previous boxes only when `diff.max() <= 3`. Small UI popups (2FA toasts, password reveals, inline tokens) bypass the cache instead of being skipped.
- **Stage 1 (`models/detector.py`):** Depthwise-separable FPN trained on `640x640` aspect-preserving letterboxed BGR frames. Outputs stride-2 (`320x320`) logits with vertically shrunk text-line kernels on channel 0 (prevents adjacent UI lines from merging) and unshrunk QR masks on channel 1. Distilled offline on `3,429` `COCO val2017` photos using Apache 2.0 `PP-OCRv6_tiny_det` as a teacher; no teacher weights or Paddle code ship here.
- **Stage 2 (`models/line_ocr.py`):** Pure-CNN SVTR-Tiny-style CTC recognizer over `97` classes (printable ASCII + bullet/blank) with zero RNN/GRU/LSTM ops. Static batch `B=32` avoids CoreML recompilation (`0.88 ms` per 32-line batch on M4 Pro). Wide lines (`w/h > 8.0`) are split with `22%` overlap and stitched via fuzzy suffix-prefix alignment before Stage 3.
- **Stage 3 (`models/layout_transformer.py`):** `CharEncoder` (1D CNN with folded `BatchNorm1d`) fused with normalized 2D geometry (`[x/W, y/H, w/W, h/H, min(w/h, 20)/20, 0.0]`), fed into a 3-layer `TransformerEncoder`. Predicts box-level logits (`BOX_THRESH = 0.35`) and character-span logits for sub-line masking. A 2-frame temporal hold (`HOLD_FRAMES = 2`) steadies boxes across brief OCR flicker.

### Inference Latency (Apple M4 Pro, `24 GB`)

Measured across the full StreamBench 1.1 evaluation suite (`2h 58m 27s` total runtime, zero crashes) using ONNX Runtime CoreML EP (Stages 1 and 2) + CPU EP (Stage 3):

| Track | Mean | p95 | Max |
| --- | ---: | ---: | ---: |
| Classic (`400` videos) | `21.07 ms` | `33.66 ms` | `292.78 ms` |
| Street (`60` videos) | `15.49 ms` | `23.61 ms` | `190.10 ms` |

## Official Full StreamBench 1.1 Results

All numbers below are from the full 560-video/session suite (`400` Classic + `60` Street + `100` Clean), not `--quick`. StreamBench 1.1 scores each track separately without a combined average.

- **Model / config:** `Flinch v9` (`BOX_THRESH = 0.35`, `MAX_CHARS = 128`, `HOLD_FRAMES = 2`, `320x180` frame diff `max <= 3`)
- **Hardware:** MacBook Pro M4 Pro (`24 GB`, macOS, ONNX Runtime CoreML EP + CPU EP)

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
| Wait shown | `98.73%` | `99.93%` | — |

### Classic Leaderboard Context (StreamBench 1.1, Dec 16, 2026)

| System | Classic Score | Notes |
| --- | ---: | --- |
| Blink (`Blink-4.3M`) | `75.5` | Proprietary reference model by StreamBench author |
| **Flinch (`v9`, `2.70M`)** | **`39.37`** | **Open weights (Apache 2.0), `10.31 MB` ONNX, `33.66 ms` p95 on M4 Pro** |
| GLiNER2 + OCR | `35.4` | External OCR + transformer NER |
| NVIDIA GLiNER-PII + OCR | `35.2` | External OCR + GLiNER-PII |
| OpenAI Privacy Filter + OCR | `31.3` | External OCR + privacy filter |
| OCR rules | `25.9` | Regex / rule baseline |
| Microsoft Presidio + OCR | `16.1` | External OCR + Presidio |
| Video Redactor | `15.6` | Baseline redactor |
| OBS YTSucks + OCR | `12.0` | Baseline OBS plugin |

### Clean Track Word Loss by Layout

`browser`: `0.000%` | `analytics`: `0.000%` | `scoreboard`: `0.030%` | `editor`: `0.036%` | `media`: `0.068%` | `terminal`: `0.291%` | `assistant`: `0.378%` | `settings`: `0.645%` | `sheet`: `1.448%` | `teamchat`: `3.289%`

### Honest Limitations (`v9`) and `v10` Roadmap

Flinch `v9` is a baseline, not a security guarantee. On the full Classic suite, `34 / 38` secret kinds improved from `v8` to `v9` (for example `giftcard` `90.77% -> 18.46%`, `privkey` `91.09% -> 24.22%`, `webhook` `100.00% -> 35.48%`, `gamekey` `67.69% -> 12.31%`, `totp` `63.49% -> 11.11%`). The weakest remaining categories:

| Secret Kind | Leaked / Total | Leak % | Primary Cause |
| --- | ---: | ---: | --- |
| `seed` | `65 / 65` | `100.00%` | Multi-word BIP-39 mnemonics not yet modeled as grouped spans |
| `password` | `1,573 / 1,684` | `93.41%` | Context-dependent plain-text passwords next to form labels |
| `cvc` | `208 / 223` | `93.27%` | 3-4 digit numbers needing tight 2D `CVC`/`CVV` label pairing |
| `expiry` | `205 / 223` | `91.93%` | `MM/YY` dates excluded from generic date redaction to protect Clean loss |
| `dob` | `113 / 123` | `91.87%` | Dates requiring explicit `DOB` / `Date of Birth` context |
| `widget` | `102 / 117` | `87.18%` | Stream overlay widget URLs under-represented in training |
| `connstr` | `133 / 165` | `80.61%` | Long DB URIs splitting across chunk boundaries |

Planned for `v10`:
1. BIP-39 mnemonic block detection for `seed` phrases.
2. Denser multi-line form/table context pairing for `password`, `cvc`, `expiry`, and `dob`.
3. Expanded synthetic coverage for `widget` overlay URLs and database `connstr` URIs.
4. Non-Latin script coverage (`ru`, `ja`, `ko`, `zh`, `kk`) and small-text recall (`0-11 px` intercoms/house numbers) for Street, currently `11.61 / 100` with a `97`-class ASCII recognizer.

## What Broke & How We Fixed It

These regressions happened during development on a single RTX 4060 (`bf16` AMP, `32 GB` DDR5, zero cloud GPUs):

1. **Multi-line merging (`10.9%` recall):** Early `96x160` binary masks fused stacked terminal/editor lines into single blobs. Moving to `320x320` stride-2 outputs with vertically shrunk DBNet-style kernels (unshrunk QR masks) pushed pixel coverage to `79%-98%`.
2. **CoreML BiGRU stall (`91 ms` p95):** A dynamic-batch BiGRU forced graph recompilation and RNN fallback on CoreML. Replacing it with a pure-CNN SVTR-Tiny-style encoder at static `B=32` (`[32, 1, 32, 192]`) cut Stage 2 to `0.88 ms` per 32-line batch on M4 Pro (`103x` faster).
3. **`"eyJhbGci"` hallucinations:** Over-sampling JWT prefixes in synthetic OCR caused Stage 2 to read low-contrast clocks and tabs as `"eyJhbGci"`, which Stage 3 then redacted. Rebalancing the OCR generator to 50/50 uniform-entropy lines dropped those hallucinations to zero.
4. **Portrait street squash (`0.00` Street):** Resizing `720x1280` vertical video to `640x384` crushed street signs beyond reading. Switching to `640x640` letterboxing plus offline `PP-OCRv6_tiny_det` distillation on `3,429` `COCO val2017` photos lifted mid-frame Street recall from `8/43` to `19/43`.
5. **Wide-box stubbing (`+12.59` quick Classic):** Feeding 14-character chunks of split JWTs/URLs directly into Stage 3 lost token context. Adding `22%` overlap chunking and fuzzy overlap stitching before Stage 3 recovered `+12.59` points on `--quick` Classic (`48.67 -> 61.26`) without retraining.
6. **`"Harbor"` / `"Summit"` memorization (`21.9%` scoreboard loss):** Small synthetic street-name pools made Stage 3 memorize those words and redact game scoreboards. Expanding vocabularies and adding scoreboard hard negatives dropped full Clean `scoreboard` word loss to `0.030%`.
7. **`v8` full-suite drop (`65.79` quick vs `20.23` full):** Three stacked bugs surfaced only on the full 400-video suite: a `160x96` frame-diff cache (`mean < 0.5 & max < 25`) skipped `~25%` of small UI secret pops, `MAX_CHARS = 64` truncated long tokens, and 18 of 38 secret kinds were missing from Stage 3 training data. `v9` fixed all three (`320x180` `max <= 3`, `MAX_CHARS = 128`, `80,000` frames across all 38 kinds with `53,982` stitch/prefix-noisy boxes and `30,989` boxes `>64` chars, `BOX_THRESH = 0.35`, `HOLD_FRAMES = 2`), lifting full Classic from `20.23` to `39.37`.

## Evaluating with StreamBench 1.1

StreamBench 1.1 (`https://github.com/IgorBlink/StreamBench`) is not included in this repository because its `NOTICE.md` states that no public license has been selected for its code, data, or artwork. To reproduce the numbers, install StreamBench separately from upstream and point it at `eval/streambench_system.py` with your downloaded `checkpoints/` weights.

## Training Data Attribution & License

Code and `v9` weights are released under **Apache License 2.0** (`Copyright 2026 Abhishek Khanra`). See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Offline training components (none redistributed in this repo or weight bundle):
- [PaddlePaddle/PP-OCRv6_tiny_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx) (Apache 2.0): offline Stage 1 distillation teacher only.
- [COCO val2017](http://images.cocodataset.org/zips/val2017.zip) (CC-BY 4.0): `3,429` photos for Stage 1 distillation and street compositing.
- [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) (CC-BY 4.0): Stage 3 PII diversity (generic date/time/job-title labels excluded).
- [piimb/privy](https://huggingface.co/datasets/piimb/privy) (MIT): Stage 3 developer JSON/SQL/XML/API log secret patterns.
