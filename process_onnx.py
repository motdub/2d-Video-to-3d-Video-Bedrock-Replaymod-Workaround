#!/usr/bin/env python
"""Pure Python depth inference using ONNX directly (no exe needed)."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


def build_session(model_path: str, device: str = "gpu"):
    """Create an ONNX InferenceSession. device='gpu' tries CUDA first."""
    if not HAS_ONNX:
        raise RuntimeError("onnxruntime not installed. Run install_deps.py first.")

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


def run_depth_onnx(frame: np.ndarray, session, target_size=(1280, 720)):
    """Run Depth Anything V2 ViT-S ONNX model on a single frame.

    The model requires a fixed 518×518 input. We resize to that size
    for inference, then resize the depth output back to target_size so
    it matches the original color frames.
    """
    MODEL_SIZE = 518  # fixed input size for depth_anything_v2_vits.onnx
    input_name = session.get_inputs()[0].name
    orig_h, orig_w = frame.shape[:2]
    tw, th = target_size  # target_size is (width, height): tw=1280, th=720

    # Resize to model's required 518×518
    img_resized = np.array(
        Image.fromarray(frame).resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
    )

    img = img_resized.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))   # HWC → CHW
    img = np.expand_dims(img, 0)         # → (1, 3, 518, 518)

    depth = session.run(None, {input_name: img})[0]
    depth = depth[0, 0]                  # (1, 1, H, W) → (H, W)

    depth_normalized = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    depth_image = (depth_normalized * 255).astype(np.uint8)

    # Resize depth map back to target size (e.g. 1280×720)
    depth_image = np.array(
        Image.fromarray(depth_image).resize((tw, th), Image.Resampling.BILINEAR)
    )
    return depth_image


def process_directory(input_dir: Path, output_dir: Path, model_path: str, device: str = "gpu"):
    """Process all PNG frames in input_dir, write depth PNGs to output_dir."""
    session = build_session(model_path, device=device)

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(input_dir.glob("frame_*.png"))
    total = len(frames)
    print(f"Processing {total} frames…", flush=True)

    for i, frame_path in enumerate(frames):
        frame = np.array(Image.open(frame_path).convert("RGB"))
        depth = run_depth_onnx(frame, session)
        Image.fromarray(depth).save(output_dir / f"frame_{i:05d}.png")
        if i % 10 == 0:
            print(f"Frame {i}/{total}", flush=True)

    print(f"Done. {total} depth frames written to {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Batch depth inference via ONNX")
    parser.add_argument("--input",  required=True, help="Input frames directory")
    parser.add_argument("--output", required=True, help="Output depth frames directory")
    parser.add_argument("--model",  default="depth_anything_small.onnx", help="ONNX model path")
    parser.add_argument("--device", default="gpu", choices=["gpu", "cpu"],
                        help="Inference device: gpu (CUDA) or cpu")
    args = parser.parse_args()

    process_directory(args.input, args.output, args.model, device=args.device)


if __name__ == "__main__":
    main()
