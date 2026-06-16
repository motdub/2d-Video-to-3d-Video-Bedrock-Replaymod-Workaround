"""
pipeline.py  —  DISPLACE USE EDITION 2
=======================================
CPU-only depth-map generation pipeline.
No GPU, no CUDA, no ONNX in this file.

Imported by app.py — can also be run directly:
    python pipeline.py  --video my.mp4  --workers 8

Output file naming
------------------
  output/color/color_1.jpg   …  color_N.jpg
  output/depth/depth_1.png   …  depth_N.png

Frame numbers are 1-based so color_1 / depth_1 are the same logical frame.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE          = Path(__file__).parent.resolve()
ROOT          = HERE.parent
ONNX_MODEL    = ROOT / "depth_anything_small.onnx"
OUTPUT_DIR    = HERE / "output"
COLOR_DIR     = OUTPUT_DIR / "color"
DEPTH_DIR     = OUTPUT_DIR / "depth"
MANIFEST      = OUTPUT_DIR / "manifest.json"
_WORKER_SCRIPT = HERE / "_depth_worker.py"
TARGET_FPS    = 24


# ═══════════════════════════════════════════════════════════════════════════════
#  Utility
# ═══════════════════════════════════════════════════════════════════════════════
def find_ffmpeg() -> str | None:
    """Return path to ffmpeg binary, or None if not found."""
    for candidate in ["ffmpeg", "ffmpeg.exe"]:
        try:
            subprocess.run([candidate, "-version"], capture_output=True, check=True)
            return candidate
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass
    for p in [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        str(ROOT / "ffmpeg.exe"),
    ]:
        if Path(p).exists():
            return p
    return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Pipeline worker thread
# ═══════════════════════════════════════════════════════════════════════════════
class PipelineWorker(threading.Thread):
    """
    Orchestrates the full pipeline in a background thread.
    All output goes through msg_queue so the GUI stays on the main thread.

    Queue message shapes:
        {"kind": "log",          "text": str}
        {"kind": "frame_count",  "count": int}
        {"kind": "progress",     "current": int, "total": int,
                                 "fps": float, "eta": float}
        {"kind": "done",         "frame_count": int}
        {"kind": "error",        "text": str}
        {"kind": "cancelled"}
    """

    def __init__(self, video_path: Path | None, msg_queue: queue.Queue,
                 skip_extraction: bool = False,
                 skip_depth: bool = False,
                 num_workers: int | None = None):
        super().__init__(daemon=True)
        self.video_path      = video_path
        self.q               = msg_queue
        self.skip_extraction = skip_extraction
        self.skip_depth      = skip_depth
        self.num_workers     = num_workers or os.cpu_count() or 1
        self._stop_event     = threading.Event()
        self._cpu_procs: list[subprocess.Popen] = []

    # ── Control ───────────────────────────────────────────────────────────────
    def stop(self):
        self._stop_event.set()
        for proc in self._cpu_procs:
            try:
                proc.terminate()
            except Exception:
                pass

    def _stopped(self) -> bool:
        return self._stop_event.is_set()

    def _send(self, kind: str, **kw):
        self.q.put({"kind": kind, **kw})

    # ── Step 1: Extract frames via ffmpeg ─────────────────────────────────────
    def _extract_frames(self, ffmpeg: str) -> int:
        COLOR_DIR.mkdir(parents=True, exist_ok=True)
        self._send("log", text=f"Extracting frames from: {self.video_path.name}")
        # Output: color_1.jpg, color_2.jpg, ...  (ffmpeg %d starts at 1)
        cmd = [
            ffmpeg, "-y", "-i", str(self.video_path),
            "-threads", "0",          # ffmpeg uses all cores
            "-vf", f"fps={TARGET_FPS}",
            "-q:v", "2",
            str(COLOR_DIR / "color_%d.jpg"),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{result.stderr[-1200:]}")
        count = len(sorted(COLOR_DIR.glob("color_*.jpg")))
        self._send("log", text=f"Extracted {count} frames at {TARGET_FPS} FPS")
        return count

    # ── Step 2: Generate depth maps — N parallel CPU worker processes ─────────
    def _generate_depth(self, frame_count: int):
        DEPTH_DIR.mkdir(parents=True, exist_ok=True)

        if not _WORKER_SCRIPT.exists():
            raise RuntimeError(
                f"_depth_worker.py not found:\n{_WORKER_SCRIPT}\n"
                "Ensure all USE EDITION 2 files are present."
            )
        if not ONNX_MODEL.exists():
            raise RuntimeError(
                f"ONNX model not found:\n{ONNX_MODEL}\n"
                "Run download_model.py from the project root."
            )

        n               = min(self.num_workers, frame_count)
        total_cores     = os.cpu_count() or 1
        threads_per_wkr = max(1, total_cores // n)

        self._send("log",
                   text=f"CPU depth: {n} workers × {threads_per_wkr} threads, "
                        f"{frame_count} frames total")

        # Split frames into n equal chunks (1-based frame IDs)
        chunk_size = (frame_count + n - 1) // n
        chunks = []
        for w in range(n):
            s = w * chunk_size + 1          # 1-based start
            e = min(s + chunk_size, frame_count + 1)   # exclusive 1-based end
            if s < e:
                chunks.append((w, s, e))

        completed = [0]
        lock      = threading.Lock()
        t_start   = time.time()

        def read_stdout(proc, worker_id):
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("PROGRESS:"):
                    with lock:
                        completed[0] += 1
                        done = completed[0]
                    elapsed  = time.time() - t_start
                    fps_p    = done / elapsed if elapsed > 0 else 0
                    eta      = (frame_count - done) / fps_p if fps_p > 0 else 0
                    self._send("progress",
                               current=done, total=frame_count,
                               fps=fps_p, eta=eta)
                elif line.startswith("ERROR:"):
                    self._send("log", text=f"[W{worker_id}] ⚠ {line}")
                elif line.startswith("DONE:"):
                    self._send("log", text=f"[W{worker_id}] chunk complete ✓")

        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

        # Spawn ALL subprocesses first so they all start loading ONNX simultaneously
        spawned = []
        for w_id, start, end in chunks:
            if self._stopped():
                break
            cmd = [
                sys.executable, str(_WORKER_SCRIPT),
                "--start",     str(start),
                "--end",       str(end),
                "--model",     str(ONNX_MODEL),
                "--color-dir", str(COLOR_DIR),
                "--depth-dir", str(DEPTH_DIR),
                "--worker-id", str(w_id),
                "--threads",   str(threads_per_wkr),
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                creationflags=flags,
            )
            self._cpu_procs.append(proc)
            spawned.append((proc, w_id))
            self._send("log", text=f"Worker {w_id} started  (frames {start}–{end - 1})")

        # Start reader threads for all spawned processes
        running = []
        for proc, w_id in spawned:
            t = threading.Thread(target=read_stdout, args=(proc, w_id), daemon=True)
            t.start()
            running.append((proc, t))

        # Wait for completion (or stop signal)
        for proc, t in running:
            if self._stopped():
                try:
                    proc.terminate()
                except Exception:
                    pass
            else:
                proc.wait()
            t.join(timeout=5)

        self._cpu_procs.clear()

        if not self._stopped():
            self._send("log",
                       text=f"All {len(chunks)} workers finished "
                            f"({completed[0]}/{frame_count} frames)")

    # ── Main run ──────────────────────────────────────────────────────────────
    def run(self):
        try:
            # Step 1 — frame extraction
            if self.skip_extraction:
                frames = sorted(COLOR_DIR.glob("color_*.jpg"))
                frame_count = len(frames)
                self._send("log", text=f"Using {frame_count} existing color frames")
            else:
                ffmpeg = find_ffmpeg()
                if ffmpeg is None:
                    raise RuntimeError(
                        "ffmpeg not found — install it and add to PATH, "
                        "or place ffmpeg.exe in the project root."
                    )
                frame_count = self._extract_frames(ffmpeg)

            if frame_count == 0:
                raise RuntimeError("No frames found after extraction.")

            self._send("frame_count", count=frame_count)

            # Step 2 — depth generation
            if self.skip_depth:
                self._send("log", text="Using existing depth maps (skip_depth=True)")
            else:
                self._send("log",
                           text=f"Generating depth maps for {frame_count} frames "
                                f"[CPU ×{self.num_workers}]…")
                self._generate_depth(frame_count)

            if self._stopped():
                self._send("cancelled")
                return

            # Step 3 — write manifest
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            MANIFEST.write_text(json.dumps(
                {"frame_count": frame_count, "fps": TARGET_FPS}, indent=2
            ))
            self._send("log", text="Manifest written ✓")
            self._send("done", frame_count=frame_count)

        except Exception as e:
            self._send("error", text=str(e))


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI entry point (run without GUI)
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="DISPLACE USE EDITION 2 — CLI pipeline")
    p.add_argument("--video",   required=False, help=".mp4 input file")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                   help="Number of CPU worker processes")
    p.add_argument("--skip-extraction", action="store_true")
    p.add_argument("--skip-depth",      action="store_true")
    args = p.parse_args()

    q = queue.Queue()

    video = Path(args.video) if args.video else None
    worker = PipelineWorker(
        video_path=video,
        msg_queue=q,
        skip_extraction=args.skip_extraction,
        skip_depth=args.skip_depth,
        num_workers=args.workers,
    )
    worker.start()

    while True:
        msg = q.get()
        kind = msg["kind"]
        if kind == "log":
            print(msg["text"])
        elif kind == "progress":
            cur, total, fps_p = msg["current"], msg["total"], msg["fps"]
            eta = msg["eta"]
            pct = cur / total * 100
            print(f"\r  {pct:5.1f}%  frame {cur}/{total}  {fps_p:.2f} fr/s  ETA {eta:.0f}s",
                  end="", flush=True)
        elif kind == "done":
            print(f"\nDone — {msg['frame_count']} frames processed.")
            break
        elif kind in ("error", "cancelled"):
            print(f"\n{kind.upper()}: {msg.get('text', '')}")
            break
