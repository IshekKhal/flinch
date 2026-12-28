## Summary

Describe what changed and why.

## Checklist

- [ ] No `.onnx`, `.pt`, `.pth`, or unapproved video/image binaries are committed.
- [ ] No hardcoded local paths, real secrets, or StreamBench code/media are included.
- [ ] Ran `python -m py_compile flinch.py redact.py scripts/download_weights.py eval/streambench_system.py models/det_postprocess.py models/ocr_vocab.py models/detector.py models/line_ocr.py models/layout_transformer.py`.
- [ ] Updated `README.md` or `CHANGELOG.md` if behavior, CLI flags, or benchmarks changed.
