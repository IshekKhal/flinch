# Contributing to Flinch

Thanks for helping improve Flinch.

## Local Setup

```bash
git clone https://github.com/IshekKhal/flinch.git
cd flinch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
hf download ishekkhal/flinch --local-dir checkpoints
```

Install `requirements-models.txt` only if you edit or import the PyTorch definitions in `models/`.

## Running Flinch Locally

```bash
python redact.py --input path/to/synthetic_image.png --output out.png --mode black
```

## Reporting Missed Secrets or False Positives

- Use the **Missed Secret / False Positive** issue form.
- Attach or describe **strictly synthetic examples** using placeholder values (for example `sk-live-FakeExample0000...`).
- Never upload real credentials, personal PII, or StreamBench media/frames.

## Pull Request Checks

Before opening a pull request, run the same checks CI runs:

```bash
python -m py_compile flinch.py redact.py scripts/download_weights.py eval/streambench_system.py models/det_postprocess.py models/ocr_vocab.py models/detector.py models/line_ocr.py models/layout_transformer.py
```

Keep pull requests small, avoid committing `.onnx`, `.pt`, `.pth`, or media binaries (except approved docs assets under `assets/`), and never add hardcoded local paths.

## Code of Conduct

All participants are expected to follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
