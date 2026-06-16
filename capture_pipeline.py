#!/usr/bin/env python
"""Screen capture + depth inference pipeline for real-time 3D effect."""

import argparse
import os
import time
import threading
import queue
from pathlib import Path

import mss
import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


def load_onnx_model(model_path: str, device: str = "gpu"):
    """Load the ONNX depth model. device='gpu' tries CUDA first, 'cpu' forces CPU only."""
    if not HAS_ONNX:
        raise RuntimeError("onnxruntime not installed. Run install_deps.py first.")
    
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    if device == "cpu":
        providers = ['CPUExecutionProvider']
        print("ONNX device: CPU", flush=True)
    else:
        providers = ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider']
        print("ONNX device: GPU (CUDA preferred)", flush=True)
    
    session = ort.InferenceSession(model_path, sess_options=options, providers=providers)
    active = session.get_providers()[0] if session.get_providers() else "unknown"
    print(f"Active provider: {active}", flush=True)
    return session


def preprocess_image(image: np.ndarray, target_size=(1280, 720)):
    """Stretch-resize image to target_size (width, height) — no black bars."""
    tw, th = target_size  # target_size is (width, height): tw=1280, th=720
    resized = Image.fromarray(image).resize((tw, th), Image.Resampling.LANCZOS)
    return np.array(resized), (0, 0, th, tw)


def run_depth_inference(session, frame: np.ndarray):
    """Run depth inference on a frame.
    
    Depth Anything V2 ViT-S (ONNX) requires a fixed 518×518 input.
    We resize the frame down before inference, then resize the depth
    map back to the original frame size so it matches the color frames.
    """
    MODEL_SIZE = 518  # fixed input size for depth_anything_v2_vits.onnx
    orig_h, orig_w = frame.shape[:2]

    # Resize to model input size
    img_resized = np.array(
        Image.fromarray(frame).resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
    )

    img = img_resized.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))   # HWC → CHW
    img = np.expand_dims(img, 0)         # → (1, 3, 518, 518)

    input_name = session.get_inputs()[0].name
    depth = session.run(None, {input_name: img})[0]
    depth = depth[0, 0]                  # (1, 1, H, W) → (H, W)

    # Normalize to 0–255 grayscale
    depth_min, depth_max = depth.min(), depth.max()
    depth_normalized = (depth - depth_min) / (depth_max - depth_min + 1e-8)
    depth_image = (depth_normalized * 255).astype(np.uint8)

    # Resize depth map back to original frame dimensions (e.g. 1280×720)
    depth_image = np.array(
        Image.fromarray(depth_image).resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    )

    return depth_image


def worker_thread(session, input_queue, output_dir, frame_counter):
    """Worker thread for parallel depth inference."""
    while True:
        item = input_queue.get()
        if item is None:
            input_queue.task_done()
            break
        
        frame, idx = item
        depth = run_depth_inference(session, frame)
        Image.fromarray(depth).save(output_dir / f"frame_{idx:05d}.png")
        print(f"Processed frame {idx}")
        input_queue.task_done()


def capture_screen(output_dir: Path, fps: int, duration: int, model_path: str = None, device: str = "gpu"):
    """Main capture loop with optional depth inference pipeline.
    
    If duration == 0, runs indefinitely until a .stop_capture file appears in output_dir.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(exist_ok=True)
    
    # Remove any stale stop signal from a previous run
    stop_file = output_dir / ".stop_capture"
    if stop_file.exists():
        stop_file.unlink()
    
    session = None
    input_queue = None
    worker = None
    
    if model_path and Path(model_path).exists():
        session = load_onnx_model(model_path, device=device)
        depth_dir = output_dir / "depth_frames"
        depth_dir.mkdir(exist_ok=True)
        input_queue = queue.Queue(maxsize=fps * 2)
        worker = threading.Thread(target=worker_thread, args=(session, input_queue, depth_dir, 0))
        worker.start()
    
    target_size = (1280, 720)
    frame_delay = 1.0 / fps
    indefinite = (duration == 0)
    total_frames = None if indefinite else int(fps * duration)
    
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        start_time = time.time()
        frame_idx = 0
        
        while True:
            # Check stop condition
            if not indefinite and frame_idx >= total_frames:
                break
            if indefinite and stop_file.exists():
                print("Stop signal received. Ending capture.")
                break
            
            capture_start = time.time()
            
            sct_img = sct.grab(monitor)
            frame = np.array(sct_img)[:, :, :3]
            frame = frame[:, :, ::-1]
            
            frame_resized, _ = preprocess_image(frame, target_size)
            
            Image.fromarray(frame_resized).save(frames_dir / f"frame_{frame_idx:05d}.png")
            
            if session and input_queue:
                input_queue.put((frame_resized.copy(), frame_idx))
            
            frame_idx += 1
            
            elapsed = time.time() - capture_start
            sleep_time = max(0, frame_delay - elapsed)
            time.sleep(sleep_time)
            
            if frame_idx % 30 == 0:
                if indefinite:
                    print(f"Captured {frame_idx} frames", flush=True)
                else:
                    print(f"Captured {frame_idx}/{total_frames} frames", flush=True)
    
    if worker:
        input_queue.put(None)
        worker.join()
    
    # Clean up stop file
    if stop_file.exists():
        stop_file.unlink()
    
    total_time = time.time() - start_time
    actual_fps = frame_idx / total_time if total_time > 0 else 0
    print(f"Capture complete: {frame_idx} frames in {total_time:.1f}s ({actual_fps:.1f} fps)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Screen capture + depth inference pipeline")
    parser.add_argument("--fps", type=int, default=24, help="Capture FPS")
    parser.add_argument("--duration", type=int, default=10, help="Duration in seconds")
    parser.add_argument("--output", type=str, default="./session", help="Output directory")
    parser.add_argument("--model", type=str, default="depth_anything_small.onnx", help="ONNX model path")
    parser.add_argument("--no-depth", action="store_true", help="Skip depth inference")
    parser.add_argument("--device", type=str, default="gpu", choices=["gpu", "cpu"],
                        help="Inference device: gpu (CUDA) or cpu")
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    model_path = None if args.no_depth else args.model
    
    capture_screen(output_dir, args.fps, args.duration, model_path, device=args.device)


if __name__ == "__main__":
    main()