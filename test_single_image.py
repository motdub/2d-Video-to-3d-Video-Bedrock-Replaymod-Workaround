#!/usr/bin/env python
"""
DISPLACE-MINECRAFT — Single-Image Debug Tool
Runs the full resize → depth inference pipeline on one image.
Outputs: <name>_color.png  (stretched to output size)
         <name>_depth.png  (grayscale depth map, same size)

Usage examples:
    py test_single_image.py --input screenshot.png
    py test_single_image.py --input screenshot.png --device cpu
    py test_single_image.py --input screenshot.png --size 1280x720 --output ./debug_out
"""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

# ─────────────────────────────────────────────────────────────────────────────
MODEL_SIZE = 518  # fixed input size for depth_anything_v2_vits.onnx
BASE_DIR   = Path(__file__).parent.resolve()
# ─────────────────────────────────────────────────────────────────────────────


def load_model(model_path: str, device: str = "gpu"):
    if not HAS_ONNX:
        raise RuntimeError("onnxruntime not installed — run install_deps.py first.")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if device == "cpu":
        providers = ["CPUExecutionProvider"]
        print("ONNX device: CPU", flush=True)
    else:
        providers = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        print("ONNX device: GPU (CUDA preferred)", flush=True)
    session = ort.InferenceSession(model_path, sess_options=options, providers=providers)
    active = session.get_providers()[0] if session.get_providers() else "unknown"
    print(f"Active provider: {active}", flush=True)
    return session


def run_depth(session, frame: np.ndarray, output_size=(1280, 720)):
    """Resize to 518×518, run model, resize depth back to output_size."""
    tw, th = output_size

    img_resized = np.array(
        Image.fromarray(frame).resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
    )
    img = img_resized.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))   # HWC → CHW
    img = np.expand_dims(img, 0)         # → (1, 3, 518, 518)

    input_name = session.get_inputs()[0].name
    t0 = time.perf_counter()
    out = session.run(None, {input_name: img})[0]
    inference_ms = (time.perf_counter() - t0) * 1000

    # Handle both [1, H, W] and [1, 1, H, W] output shapes
    if out.ndim == 4:
        raw = out[0, 0]   # [1, 1, H, W] → [H, W]
    elif out.ndim == 3:
        raw = out[0]      # [1, H, W]    → [H, W]
    else:
        raw = out         # already [H, W]
    print(f"  Model output shape: {out.shape} -> using raw shape: {raw.shape}", flush=True)

    depth_norm = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
    depth_u8   = (depth_norm * 255).astype(np.uint8)

    # Resize depth back to output_size (PIL takes width, height)
    depth_out = np.array(
        Image.fromarray(depth_u8).resize((tw, th), Image.Resampling.BILINEAR)
    )
    return depth_out, inference_ms


def main():
    parser = argparse.ArgumentParser(
        description="Single-image depth inference test — no screen capture, just one PNG/JPG."
    )
    parser.add_argument("--input",  required=True,
                        help="Path to input image (PNG, JPG, BMP, …)")
    parser.add_argument("--output", default=None,
                        help="Output folder (default: same folder as input)")
    parser.add_argument("--model",  default="depth_anything_small.onnx",
                        help="ONNX model path (default: depth_anything_small.onnx next to script)")
    parser.add_argument("--device", default="gpu", choices=["gpu", "cpu"],
                        help="Inference device  (default: gpu)")
    parser.add_argument("--size",   default="1280x720",
                        help="Output WxH in pixels  (default: 1280x720)")
    args = parser.parse_args()

    # ── Validate input ────────────────────────────────────────────────
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}")
        return 1

    try:
        w_str, h_str = args.size.lower().split("x")
        output_size = (int(w_str), int(h_str))
    except ValueError:
        print(f"ERROR: --size must be WxH, e.g. 1280x720 — got '{args.size}'")
        return 1

    tw, th = output_size

    # Model path: absolute, or relative to script folder
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path
    if not model_path.exists():
        print(f"ERROR: model not found: {model_path}")
        print("  Run install_deps.py (Fix All) to download it automatically.")
        return 1

    out_dir = Path(args.output) if args.output else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Summary ───────────────────────────────────────────────────────
    print("-" * 56)
    print(f"  Input  : {input_path}")
    print(f"  Model  : {model_path}")
    print(f"  Device : {args.device}")
    print(f"  Output : {tw}x{th} -> {out_dir}")
    print("-" * 56)

    # ── Load & resize input image ─────────────────────────────────────
    t0 = time.perf_counter()
    orig = np.array(Image.open(input_path).convert("RGB"))
    print(f"Original size : {orig.shape[1]}×{orig.shape[0]} px")

    # Stretch to output size — no black bars
    color_frame = np.array(
        Image.fromarray(orig).resize((tw, th), Image.Resampling.LANCZOS)
    )
    print(f"Resized to    : {tw}×{th} px  ({(time.perf_counter()-t0)*1000:.1f} ms)")

    # ── Load model ────────────────────────────────────────────────────
    print("\nLoading ONNX model…")
    t_load = time.perf_counter()
    session = load_model(str(model_path), args.device)
    print(f"Model loaded  : {(time.perf_counter()-t_load)*1000:.0f} ms\n")

    # ── Warm-up (first inference includes JIT / CUDA init overhead) ───
    print("Warm-up run…")
    run_depth(session, color_frame, output_size)

    # ── Timed inference ───────────────────────────────────────────────
    print("Timed run…")
    depth_frame, inf_ms = run_depth(session, color_frame, output_size)
    print(f"Inference time: {inf_ms:.1f} ms  ->  {1000/inf_ms:.0f} FPS theoretical")

    # ── Save outputs ──────────────────────────────────────────────────
    stem      = input_path.stem
    color_out = out_dir / f"{stem}_color.png"
    depth_out = out_dir / f"{stem}_depth.png"

    Image.fromarray(color_frame).save(color_out)
    Image.fromarray(depth_frame).save(depth_out)

    # Also overwrite the fixed-name DEBUG files in the project root so
    # test_viewer.html can auto-load them without any file selection.
    debug_color = BASE_DIR / "DEBUG_color.png"
    debug_depth = BASE_DIR / "DEBUG_depth.png"
    Image.fromarray(color_frame).save(debug_color)
    Image.fromarray(depth_frame).save(debug_depth)

    print()
    print(f"[OK] Color saved : {color_out}")
    print(f"[OK] Depth saved : {depth_out}")
    print(f"[OK] DEBUG Color : {debug_color}")
    print(f"[OK] DEBUG Depth : {debug_depth}")
    print("-" * 56)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
