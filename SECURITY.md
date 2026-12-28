# Security Policy

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories:

https://github.com/IshekKhal/flinch/security/advisories/new

Do **not** open a public issue for security vulnerabilities.

## Never Post Real Secrets

Never paste real API keys, tokens, passwords, seed phrases, bank details, QR codes, or personal screenshots into public issues, pull requests, or discussions. Use strictly synthetic dummy values (for example `sk-proj-FakeDemo000000...`).

## Scope & Threat Model

Flinch `v0.12.0` (`v12b`) is a real-time visual privacy safety net running locally via ONNX Runtime. It is **not** a 100% security guarantee and does not prevent screen capture leaks on its own.

In scope for security reports:
- Code execution, path traversal, or unsafe deserialization in `flinch.py`, `redact.py`, `scripts/download_weights.py`, or `eval/streambench_system.py`
- SHA256 verification bypass or supply-chain bugs in `scripts/download_weights.py`
- Unexpected network requests during local inference (after weights are downloaded)

Out of scope for security advisories (report as normal issues using synthetic examples):
- Missed secret classes or false positives (see [README.md](README.md#known-limitations-and-roadmap) for known `v0.12.0` gaps)
