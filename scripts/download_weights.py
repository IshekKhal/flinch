"""Download and SHA256-verify Flinch v0.12.0 (v12b) ONNX weights (and config.json from Hugging Face)."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import urllib.request

HF_REPO_ID = "ishekkhal/flinch"
GH_RELEASE_TAG = "v0.12.0"
GH_RELEASE_BASE = f"https://github.com/IshekKhal/flinch/releases/download/{GH_RELEASE_TAG}"

WEIGHT_SPECS = {
    "det_v9.onnx": "af76e6d5192c4c39",
    "ocr_v8_b32.onnx": "be9bbbb4bb4c801d",
    "layout_v12b.onnx": "367c0959fd850626",
}


def verify_sha256_prefix(path: Path, expected_prefix: str) -> bool:
    digest = sha256(path.read_bytes()).hexdigest()
    return digest.startswith(expected_prefix)


def download_weights(
    out_dir: Path = Path("checkpoints"),
    source: str = "hf",
    repo_id: str = HF_REPO_ID,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if source == "hf":
        from huggingface_hub import hf_hub_download

        cfg_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename="config.json",
                local_dir=str(out_dir),
            )
        )
        print(f"[ok] {cfg_path} (manifest)")

    for filename, expected_prefix in WEIGHT_SPECS.items():
        dest = out_dir / filename
        if dest.is_file() and verify_sha256_prefix(dest, expected_prefix):
            print(f"[ok] {dest} (sha256 starts with {expected_prefix})")
            continue

        if source == "hf":
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(out_dir),
            )
            dest = Path(downloaded)
        elif source == "github":
            url = f"{GH_RELEASE_BASE}/{filename}"
            print(f"[dl] {url} -> {dest}")
            urllib.request.urlretrieve(url, dest)
        else:
            raise ValueError(f"Unknown source: {source!r} (expected 'hf' or 'github')")

        if not verify_sha256_prefix(dest, expected_prefix):
            actual = sha256(dest.read_bytes()).hexdigest()[:16]
            raise RuntimeError(
                f"SHA256 mismatch for {dest}: expected prefix {expected_prefix}, got {actual}"
            )
        print(f"[ok] {dest} ({dest.stat().st_size} bytes, sha256 starts with {expected_prefix})")

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Flinch v0.12.0 (v12b) ONNX weights.")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--source", choices=("hf", "github"), default="hf")
    parser.add_argument("--repo-id", default=HF_REPO_ID)
    args = parser.parse_args()
    download_weights(out_dir=args.out_dir, source=args.source, repo_id=args.repo_id)


if __name__ == "__main__":
    main()
