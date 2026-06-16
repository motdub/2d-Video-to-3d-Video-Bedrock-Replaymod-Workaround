#!/usr/bin/env python
"""Download the Depth Anything V2 Small ONNX model if not already present."""

import urllib.request
from pathlib import Path

# Primary: fabio-sim optimized ONNX release (correct model for this project)
MODEL_URL  = "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits.onnx"
MODEL_NAME = "depth_anything_small.onnx"   # rename to this after download

FALLBACK_URL = "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.onnx"


def download(url: str, dest: Path) -> bool:
    print(f"  Downloading from: {url}")
    try:
        def _hook(count, block_size, total_size):
            if total_size > 0:
                pct = min(100, int(count * block_size * 100 / total_size))
                print(f"\r  {pct}%", end="", flush=True)
        urllib.request.urlretrieve(url, str(dest), reporthook=_hook)
        print()  # newline after progress
        return True
    except Exception as e:
        print(f"\n  Failed: {e}")
        return False


def main():
    dest = Path(MODEL_NAME)
    if dest.exists():
        size_mb = dest.stat().st_size / 1_048_576
        print(f"✅ {MODEL_NAME} already present ({size_mb:.1f} MB)")
        return

    print(f"Downloading {MODEL_NAME} (~95 MB)…")

    # Try primary source first
    if download(MODEL_URL, dest):
        size_mb = dest.stat().st_size / 1_048_576
        print(f"✅ Saved as {MODEL_NAME} ({size_mb:.1f} MB)")
        return

    # Try fallback
    print("Primary download failed — trying fallback…")
    if download(FALLBACK_URL, dest):
        size_mb = dest.stat().st_size / 1_048_576
        print(f"✅ Saved as {MODEL_NAME} ({size_mb:.1f} MB)")
        return

    print("\n❌ All downloads failed. Manual download instructions:")
    print("  1. Go to: https://github.com/fabio-sim/Depth-Anything-ONNX/releases/tag/v2.0.0")
    print("  2. Download: depth_anything_v2_vits.onnx")
    print(f"  3. Rename to: {MODEL_NAME}")
    print(f"  4. Place in: {dest.parent.resolve()}")


if __name__ == "__main__":
    main()
