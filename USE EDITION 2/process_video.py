#!/usr/bin/env python
"""
DISPLACE — USE EDITION 2
Video → Depth Map → 3D Viewer Pipeline

Usage:
    python process_video.py <input.mp4>
    python process_video.py  (will prompt for file path)

Steps:
  1. Extract all frames from the MP4 via ffmpeg
  2. Run Depth Anything V2 ONNX on every frame
  3. Write manifest.json with frame count + FPS
  4. Serve the folder via HTTP and open viewer3d.html in the browser
"""

import argparse
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

# ── Resolve paths relative to THIS file's location ──────────────────────────
HERE = Path(__file__).parent.resolve()
ROOT = HERE.parent                          # c:\DISPLACE-MINECRAFT
ONNX_MODEL = ROOT / "depth_anything_small.onnx"
OUTPUT_DIR  = HERE / "output"
COLOR_DIR   = OUTPUT_DIR / "color"
DEPTH_DIR   = OUTPUT_DIR / "depth"
MANIFEST    = OUTPUT_DIR / "manifest.json"
VIEWER      = HERE / "viewer3d.html"

TARGET_FPS  = 24

# ── Try to find ffmpeg ────────────────────────────────────────────────────────
def find_ffmpeg():
    for candidate in ["ffmpeg", "ffmpeg.exe"]:
        try:
            subprocess.run([candidate, "-version"],
                           capture_output=True, check=True)
            return candidate
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass
    # Check common Windows locations
    for p in [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        str(ROOT / "ffmpeg.exe"),
    ]:
        if Path(p).exists():
            return p
    return None


# ── Step 1: Extract frames ────────────────────────────────────────────────────
def extract_frames(video_path: Path, ffmpeg: str) -> int:
    COLOR_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n[1/3] Extracting frames from: {video_path.name}", flush=True)
    print(f"      Output → {COLOR_DIR}", flush=True)

    cmd = [
        ffmpeg, "-y", "-i", str(video_path),
        "-vf", f"fps={TARGET_FPS}",
        "-q:v", "2",
        str(COLOR_DIR / "frame_%05d.jpg"),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ffmpeg stderr:", result.stderr[-2000:])
        raise RuntimeError("ffmpeg frame extraction failed")

    frames = sorted(COLOR_DIR.glob("frame_*.jpg"))
    count = len(frames)
    print(f"      Extracted {count} frames at {TARGET_FPS} FPS", flush=True)
    return count


# ── Step 2: Generate depth maps ───────────────────────────────────────────────
def generate_depth_maps(frame_count: int):
    DEPTH_DIR.mkdir(parents=True, exist_ok=True)

    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        raise RuntimeError("numpy / Pillow not installed. Run: pip install numpy pillow")

    try:
        import onnxruntime as ort
    except ImportError:
        raise RuntimeError("onnxruntime not installed. Run: pip install onnxruntime")

    if not ONNX_MODEL.exists():
        raise RuntimeError(
            f"ONNX model not found: {ONNX_MODEL}\n"
            "Run download_model.py from the project root first."
        )

    print(f"\n[2/3] Generating depth maps for {frame_count} frames…", flush=True)

    # Build ONNX session
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(ONNX_MODEL), sess_options=options, providers=providers)
    active_provider = session.get_providers()[0] if session.get_providers() else "unknown"
    print(f"      ONNX provider: {active_provider}", flush=True)

    input_name = session.get_inputs()[0].name
    MODEL_SIZE = 518  # Depth Anything V2 fixed input

    t_start = time.time()
    frames = sorted(COLOR_DIR.glob("frame_*.jpg"))

    for i, frame_path in enumerate(frames):
        out_path = DEPTH_DIR / f"frame_{i:05d}.png"
        if out_path.exists():
            # Skip already-processed frames (resume support)
            pct = (i + 1) / frame_count * 100
            print(f"\r      Frame {i+1:>5}/{frame_count}  [{pct:5.1f}%]  (cached)", end="", flush=True)
            continue

        # Load color frame
        img_pil = Image.open(frame_path).convert("RGB")
        orig_w, orig_h = img_pil.size

        # Resize to model input
        img_resized = img_pil.resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
        img_np = np.array(img_resized, dtype=np.float32) / 255.0
        img_np = np.transpose(img_np, (2, 0, 1))   # HWC → CHW
        img_np = np.expand_dims(img_np, 0)           # → (1,3,518,518)

        # Inference
        depth = session.run(None, {input_name: img_np})[0]
        depth = depth[0, 0]                           # (H,W)

        # Normalize to 0-255
        d_min, d_max = depth.min(), depth.max()
        depth_norm = (depth - d_min) / (d_max - d_min + 1e-8)
        depth_u8 = (depth_norm * 255).astype(np.uint8)

        # Resize depth back to original frame size
        depth_img = Image.fromarray(depth_u8).resize((orig_w, orig_h), Image.Resampling.BILINEAR)
        depth_img.save(out_path)

        # Progress
        elapsed = time.time() - t_start
        fps_proc = (i + 1) / elapsed if elapsed > 0 else 0
        eta = (frame_count - i - 1) / fps_proc if fps_proc > 0 else 0
        pct = (i + 1) / frame_count * 100
        print(
            f"\r      Frame {i+1:>5}/{frame_count}  [{pct:5.1f}%]"
            f"  {fps_proc:.1f} fr/s  ETA {eta:.0f}s   ",
            end="", flush=True
        )

    elapsed_total = time.time() - t_start
    print(f"\n      Done in {elapsed_total:.1f}s", flush=True)


# ── Step 3: Write manifest ─────────────────────────────────────────────────────
def write_manifest(frame_count: int):
    data = {"frame_count": frame_count, "fps": TARGET_FPS}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(data, indent=2))
    print(f"\n[3/3] Manifest written: {MANIFEST}", flush=True)


# ── Step 4: Serve & open viewer ───────────────────────────────────────────────
class _Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HERE), **kwargs)

    def log_message(self, fmt, *args):
        pass  # Suppress request logs


def serve_and_open(port: int = 8765):
    server = http.server.HTTPServer(("127.0.0.1", port), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    url = f"http://127.0.0.1:{port}/viewer3d.html"
    print(f"\n✅ Server running at {url}", flush=True)
    print("   Press Ctrl+C to stop.", flush=True)
    webbrowser.open(url)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down server…")
        server.shutdown()


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="DISPLACE USE EDITION 2 — Video depth pipeline"
    )
    parser.add_argument("video", nargs="?", help="Path to input .mp4 file")
    parser.add_argument("--port", type=int, default=8765, help="HTTP server port")
    parser.add_argument("--skip-extraction", action="store_true",
                        help="Skip frame extraction (use existing color/ frames)")
    parser.add_argument("--skip-depth", action="store_true",
                        help="Skip depth generation (use existing depth/ frames)")
    args = parser.parse_args()

    # Resolve video path
    if args.video:
        video_path = Path(args.video).resolve()
    else:
        video_input = input("Enter path to .mp4 file: ").strip().strip('"')
        video_path = Path(video_input).resolve()

    if not args.skip_extraction and not args.skip_depth:
        if not video_path.exists():
            print(f"Error: File not found: {video_path}")
            sys.exit(1)

    # ffmpeg check
    ffmpeg = find_ffmpeg()
    if ffmpeg is None and not args.skip_extraction:
        print("Error: ffmpeg not found. Install ffmpeg and ensure it's on your PATH.")
        sys.exit(1)

    print("\n" + "="*60)
    print("  DISPLACE — USE EDITION 2  |  3D Depth Video Pipeline")
    print("="*60)

    # Step 1: Extract frames
    if args.skip_extraction:
        frames = sorted(COLOR_DIR.glob("frame_*.jpg"))
        frame_count = len(frames)
        print(f"[1/3] Skipped extraction — found {frame_count} existing color frames")
    else:
        frame_count = extract_frames(video_path, ffmpeg)

    if frame_count == 0:
        print("Error: No frames found.")
        sys.exit(1)

    # Step 2: Generate depth maps
    if args.skip_depth:
        print("[2/3] Skipped depth generation — using existing depth frames")
    else:
        generate_depth_maps(frame_count)

    # Step 3: Write manifest
    write_manifest(frame_count)

    # Step 4: Serve and open
    serve_and_open(port=args.port)


if __name__ == "__main__":
    main()
