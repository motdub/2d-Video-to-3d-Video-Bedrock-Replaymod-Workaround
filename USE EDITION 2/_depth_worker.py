#!/usr/bin/env python
"""
_depth_worker.py  —  DISPLACE USE EDITION 2  (optimised)
=========================================================
Subprocess worker: processes a frame-range chunk on CPU with maximum throughput.

Spawned by pipeline.py — do not run directly.

File naming (1-based):
  reads:   output/color/color_N.jpg
  writes:  output/depth/depth_N.png

Optimisations applied
─────────────────────
  1. C-accelerated preprocessing via ctypes (_imgproc.dll / _imgproc.so):
       normalize_hwc_to_chw  — uint8 HWC → float32 CHW in one pass, no alloc
       normalize_depth_u8    — float32 depth → uint8 in two passes, no alloc
     Graceful numpy fallback if compiler unavailable.

  2. RAM pre-load: all assigned JPEG frames are decoded into uint8 numpy arrays
     and stored in memory before the inference loop starts, eliminating disk
     seek latency during inference.

  3. Reusable input buffer: one float32[1,3,518,518] is allocated once and
     reused every frame via np.copyto / C call.  Zero per-frame malloc.

  4. Background saver thread: a queue + daemon thread writes PNG files while
     inference runs on the main thread.  Disk I/O never blocks inference.

  5. Fast PNG: compress_level=1 — ~5× faster than PIL default (level 6);
     still fully lossless.

  6. ONNX session flags:
       intra_op_num_threads  = --threads (passed by parent)
       inter_op_num_threads  = max(1, threads // 2)
       execution_mode        = ORT_PARALLEL
       enable_mem_pattern    = True
       enable_cpu_mem_arena  = True
       allow_spinning        = "0"

Protocol (stdout)
─────────────────
  PROGRESS:<frame_index>             — one frame inference complete
  SKIP:<i>:<reason>                  — frame skipped
  ERROR:<i>:<message>                — inference failed for frame i
  DONE:<worker_id>:<start>:<end>     — all frames in range processed
"""

import argparse
import queue
import sys
import threading
from pathlib import Path


# ── CLI args ──────────────────────────────────────────────────────────────────
def _parse_args():
    p = argparse.ArgumentParser(description="DISPLACE depth worker (optimised)")
    p.add_argument("--start",     type=int, required=True,  help="First frame ID (1-based, inclusive)")
    p.add_argument("--end",       type=int, required=True,  help="Last frame ID (1-based, exclusive)")
    p.add_argument("--model",     required=True)
    p.add_argument("--color-dir", required=True)
    p.add_argument("--depth-dir", required=True)
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--threads",   type=int, default=1,
                   help="ORT intra-op threads for this worker")
    return p.parse_args()


# ── C-accelerated image processing (optional) ─────────────────────────────────
def _load_c_lib():
    try:
        import importlib.util
        here = Path(__file__).parent
        spec = importlib.util.spec_from_file_location(
            "_build_imgproc", str(here / "_build_imgproc.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.load_lib()
    except Exception:
        return None


# ── Numpy fallback preprocessing ──────────────────────────────────────────────
def _preprocess_numpy(img_hwc_u8, buf_chw):
    import numpy as np
    tmp = img_hwc_u8.astype(np.float32) * (1.0 / 255.0)
    np.copyto(buf_chw[0], tmp[:, :, 0])
    np.copyto(buf_chw[1], tmp[:, :, 1])
    np.copyto(buf_chw[2], tmp[:, :, 2])


def _postprocess_numpy(depth_flat, depth_u8_buf):
    import numpy as np
    d_min = depth_flat.min()
    d_max = depth_flat.max()
    norm  = (depth_flat - d_min) / (d_max - d_min + 1e-8)
    np.multiply(norm, 255.0, out=norm)
    np.clip(norm, 0, 255, out=norm)
    np.copyto(depth_u8_buf, norm.astype(np.uint8))


# ── Background PNG saver ──────────────────────────────────────────────────────
_SAVER_SENTINEL = None

def _saver_thread(save_q: queue.Queue):
    from PIL import Image
    import numpy as np
    while True:
        item = save_q.get()
        if item is _SAVER_SENTINEL:
            break
        out_path, depth_u8_flat, orig_w, orig_h, model_h, model_w = item
        try:
            img = Image.fromarray(depth_u8_flat.reshape(model_h, model_w))
            if (orig_w, orig_h) != (model_w, model_h):
                img = img.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
            img.save(out_path, compress_level=1)
        except Exception as e:
            print(f"SAVER_ERROR:{out_path}:{e}", flush=True)
        finally:
            save_q.task_done()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = _parse_args()

    color_dir  = Path(args.color_dir)
    depth_dir  = Path(args.depth_dir)
    model_path = args.model
    threads    = max(1, args.threads)
    depth_dir.mkdir(parents=True, exist_ok=True)

    # ── Import heavy deps ─────────────────────────────────────────────────────
    try:
        import numpy as np
        from PIL import Image
        import onnxruntime as ort
    except ImportError as e:
        print(f"ERROR:import:{e}", flush=True)
        sys.exit(1)

    # ── Try to load C-accelerated preprocessing ───────────────────────────────
    import ctypes
    clib = _load_c_lib()
    use_c = clib is not None
    if use_c:
        print(f"INFO:C-accel=on worker={args.worker_id}", flush=True)
    else:
        print(f"INFO:C-accel=off(numpy-fallback) worker={args.worker_id}", flush=True)

    # ── ONNX session — fully optimised for CPU ─────────────────────────────────
    options = ort.SessionOptions()
    options.graph_optimization_level  = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode            = ort.ExecutionMode.ORT_PARALLEL
    options.intra_op_num_threads      = threads
    options.inter_op_num_threads      = max(1, threads // 2)
    options.enable_mem_pattern        = True
    options.enable_cpu_mem_arena      = True
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")

    try:
        session = ort.InferenceSession(
            model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as e:
        print(f"ERROR:model_load:{e}", flush=True)
        sys.exit(1)

    input_name = session.get_inputs()[0].name
    MODEL_SIZE  = 518   # Depth Anything V2 input resolution

    # ── Pre-allocate reusable buffers ─────────────────────────────────────────
    inp_buf      = np.empty((1, 3, MODEL_SIZE, MODEL_SIZE), dtype=np.float32)
    depth_u8_buf = np.empty(MODEL_SIZE * MODEL_SIZE, dtype=np.uint8)

    # ── Collect frame list (1-based IDs: start..end-1) ────────────────────────
    frame_ids = list(range(args.start, args.end))
    to_process = []   # (frame_id, color_path, out_path)

    for fid in frame_ids:
        color_path = color_dir / f"color_{fid}.jpg"
        out_path   = depth_dir / f"depth_{fid}.png"

        if out_path.exists():
            # Already processed — count as done immediately
            print(f"PROGRESS:{fid}", flush=True)
            continue
        if not color_path.exists():
            print(f"SKIP:{fid}:no_color_frame", flush=True)
            continue
        to_process.append((fid, color_path, out_path))

    if not to_process:
        print(f"DONE:{args.worker_id}:{args.start}:{args.end}", flush=True)
        return

    # ── RAM pre-load: decode all JPEGs into uint8 HWC arrays ─────────────────
    print(f"INFO:preload:{len(to_process)} frames worker={args.worker_id}", flush=True)
    ram_cache = {}   # fid → (uint8_hwc_array, orig_w, orig_h)

    for fid, color_path, out_path in to_process:
        try:
            img_pil = Image.open(color_path).convert("RGB")
            orig_w, orig_h = img_pil.size
            img_r   = img_pil.resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
            img_hwc = np.ascontiguousarray(np.array(img_r, dtype=np.uint8))
            ram_cache[fid] = (img_hwc, orig_w, orig_h)
        except Exception as e:
            print(f"SKIP:{fid}:preload_error:{e}", flush=True)

    # ── Start background saver thread ─────────────────────────────────────────
    save_q  = queue.Queue(maxsize=8)
    saver_t = threading.Thread(target=_saver_thread, args=(save_q,), daemon=True)
    saver_t.start()

    # ── Inference loop ────────────────────────────────────────────────────────
    if use_c:
        inp_ptr  = inp_buf.ctypes.data_as(ctypes.c_void_p)
        d_u8_ptr = depth_u8_buf.ctypes.data_as(ctypes.c_void_p)

    for fid, color_path, out_path in to_process:
        cached_data = ram_cache.get(fid)
        if cached_data is None:
            print(f"SKIP:{fid}:not_in_cache", flush=True)
            continue

        img_hwc, orig_w, orig_h = cached_data

        try:
            if use_c:
                clib.normalize_hwc_to_chw(
                    img_hwc.ctypes.data_as(ctypes.c_void_p),
                    inp_ptr,
                    ctypes.c_int(MODEL_SIZE),
                    ctypes.c_int(MODEL_SIZE),
                )
            else:
                _preprocess_numpy(img_hwc, inp_buf[0])

            # ONNX inference
            depth_raw  = session.run(None, {input_name: inp_buf})[0]
            depth_flat = depth_raw.ravel()

            if use_c:
                clib.normalize_depth_u8(
                    depth_flat.ctypes.data_as(ctypes.c_void_p),
                    d_u8_ptr,
                    ctypes.c_int(depth_flat.size),
                )
                depth_u8_out = depth_u8_buf.copy()
            else:
                _postprocess_numpy(depth_flat, depth_u8_buf)
                depth_u8_out = depth_u8_buf.copy()

            save_q.put((out_path, depth_u8_out, orig_w, orig_h,
                        MODEL_SIZE, MODEL_SIZE))

            print(f"PROGRESS:{fid}", flush=True)

        except Exception as e:
            print(f"ERROR:{fid}:{e}", flush=True)

    # ── Flush saver queue before exit ─────────────────────────────────────────
    save_q.put(_SAVER_SENTINEL)
    saver_t.join(timeout=60)

    print(f"DONE:{args.worker_id}:{args.start}:{args.end}", flush=True)


if __name__ == "__main__":
    main()
