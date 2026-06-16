#!/usr/bin/env python
"""
DISPLACE-MINECRAFT — Depth Map Inspector
Prints statistics and ASCII art of a depth map for diagnosis.

Usage:
    py inspect_depth.py
    py inspect_depth.py --depth path/to/depth.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:
    print("ERROR: Pillow not installed. Run: pip install Pillow")
    sys.exit(1)

BASE_DIR = Path(__file__).parent.resolve()


def inspect(depth_path: Path):
    print(f"\n{'='*60}")
    print(f"  Depth Map: {depth_path}")
    print(f"{'='*60}")

    img = Image.open(depth_path).convert("L")
    a = np.array(img, dtype=np.float32)
    h, w = a.shape

    print(f"\n[SIZE]    {w} x {h} pixels")
    print(f"[RANGE]   min={a.min():.1f}  max={a.max():.1f}")
    print(f"[STATS]   mean={a.mean():.1f}  std={a.std():.1f}  median={float(np.median(a)):.1f}")
    print(f"[UNIQUE]  {len(np.unique(a))} distinct values  (256 = perfect, <50 = banding/stripes)")

    # Row vs column variance
    row_stds = a.std(axis=1)
    col_stds = a.std(axis=0)
    print(f"\n[VARIATION]")
    print(f"  Row std avg : {row_stds.mean():.2f}  (LOW = horizontal bands, HIGH = varied scene)")
    print(f"  Col std avg : {col_stds.mean():.2f}  (LOW = vertical bands,   HIGH = varied scene)")

    # Histogram
    print("\n[HISTOGRAM]  (each # = ~1000 pixels)")
    hist, edges = np.histogram(a, bins=16, range=(0, 256))
    max_count = max(hist) if max(hist) > 0 else 1
    for i in range(len(hist)):
        bar = "#" * min(50, int(hist[i] / max_count * 50))
        pct = hist[i] / a.size * 100
        print(f"  {int(edges[i]):3d}-{int(edges[i+1]):3d} |{bar:<50}| {hist[i]:7d} ({pct:4.1f}%)")

    # ASCII art (80 cols x 25 rows)
    print("\n[ASCII ART]  (space=dark/far, @=bright/near)")
    chars = " .:-=+*#@"
    rows = np.linspace(0, h - 1, 30, dtype=int)
    cols = np.linspace(0, w - 1, 80, dtype=int)
    for r in rows:
        line = ""
        for c in cols:
            idx = int(a[r, c] / 256 * len(chars))
            line += chars[min(idx, len(chars) - 1)]
        print("  " + line)

    # Sample row means to detect horizontal banding
    print("\n[ROW SAMPLE]  (mean depth per row — uniform rows = horizontal stripes)")
    sample_rows = np.linspace(0, h - 1, 20, dtype=int)
    for r in sample_rows:
        bar = "#" * int(a[r].mean() / 256 * 40)
        print(f"  row {r:4d}: mean={a[r].mean():5.1f}  std={a[r].std():5.1f}  |{bar:<40}")

    print(f"\n{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Inspect a depth map PNG")
    parser.add_argument("--depth", default=None,
                        help="Path to depth map (default: DEBUG_depth.png)")
    args = parser.parse_args()

    depth_path = Path(args.depth) if args.depth else BASE_DIR / "DEBUG_depth.png"
    if not depth_path.exists():
        print(f"ERROR: depth map not found: {depth_path}")
        sys.exit(1)

    inspect(depth_path)


if __name__ == "__main__":
    main()
