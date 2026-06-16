#!/usr/bin/env python
"""
DISPLACE-MINECRAFT Launcher
Unified GUI for screen capture → depth inference → 3D viewer pipeline.
"""

import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
import subprocess
import threading
import os
import sys
import re
import importlib
import webbrowser
import http.server
import socketserver
import socket
import time
from pathlib import Path
from urllib.parse import quote

# ─────────────────────────────────────────────
#  Constants / Paths
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.resolve()
SESSIONS_DIR = BASE_DIR / "sessions"
SESSIONS_DIR.mkdir(exist_ok=True)

MODEL_PATH = BASE_DIR / "depth_anything_small.onnx"
VIEWER_HTML = BASE_DIR / "viewer.html"
CAPTURE_PY = BASE_DIR / "capture_pipeline.py"
ASSEMBLE_PY = BASE_DIR / "assemble_videos.py"
PROCESS_PY = BASE_DIR / "process_onnx.py"
PYTHON = sys.executable
INSTALL_SCRIPT = BASE_DIR / "install_deps.py"
TEST_PY          = BASE_DIR / "test_single_image.py"
TEST_VIEWER_HTML = BASE_DIR / "test_viewer.html"

# ─────────────────────────────────────────────
#  Dependency check helpers (module-level)
# ─────────────────────────────────────────────
def _pkg_ok(import_name: str) -> bool:
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        return False


def _missing_packages() -> list:
    """Return list of (import_name, pip_name) for anything not yet installed."""
    checks = [
        ("mss",            "mss"),
        ("PIL",            "Pillow"),
        ("numpy",          "numpy"),
        ("imageio_ffmpeg", "imageio-ffmpeg"),
        ("onnxruntime",    "onnxruntime-gpu"),
        ("pyvista",        "pyvista"),
    ]
    return [(imp, pip) for imp, pip in checks if not _pkg_ok(imp)]


# HTTP server for viewer (module-level, shared)
_http_server = None
_http_port = None

# ─────────────────────────────────────────────
#  Session naming helpers
# ─────────────────────────────────────────────
def _existing_session_numbers(base_name: str) -> set:
    """Return set of numeric suffixes already used for a base name."""
    nums = set()
    pattern = re.compile(rf"^{re.escape(base_name)}_(\d+)$")
    for d in SESSIONS_DIR.iterdir():
        if d.is_dir():
            m = pattern.match(d.name)
            if m:
                nums.add(int(m.group(1)))
    return nums


def next_session_name(base_name: str = "session") -> str:
    """Return next available session folder name, e.g. session_003."""
    used = _existing_session_numbers(base_name)
    n = 1
    while n in used:
        n += 1
    return f"{base_name}_{n:03d}"


def unique_session_path(name_field: str) -> Path:
    """
    Given raw user input (may or may not have _NNN suffix),
    return a guaranteed-unique Path under SESSIONS_DIR.
    """
    name_field = name_field.strip().replace(" ", "_") or "session"
    # If it already ends with _NNN pattern, strip it and re-number
    m = re.match(r"^(.*?)_(\d+)$", name_field)
    base = m.group(1) if m else name_field
    unique = next_session_name(base)
    return SESSIONS_DIR / unique


# ─────────────────────────────────────────────
#  Local HTTP server helpers
# ─────────────────────────────────────────────
def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _start_http_server():
    global _http_server, _http_port
    if _http_server is not None:
        return _http_port
    port = _find_free_port()

    handler = http.server.SimpleHTTPRequestHandler
    # Serve from project base dir so both viewer.html and sessions/ are reachable
    os.chdir(BASE_DIR)

    class QuietHandler(handler):
        def log_message(self, fmt, *args):
            pass  # suppress access log noise

    _http_server = socketserver.TCPServer(("127.0.0.1", port), QuietHandler)
    _http_server.allow_reuse_address = True
    t = threading.Thread(target=_http_server.serve_forever, daemon=True)
    t.start()
    _http_port = port
    return port


# Path to viewer_remote.py (USE EDITION 2 subfolder)
VIEWER_REMOTE_PY = BASE_DIR / "USE EDITION 2" / "viewer_remote.py"


def open_viewer_for_session(session_path: Path, log_fn=None):
    """Start HTTP server, open viewer.html, and launch the Tkinter remote control."""
    original_mp4 = session_path / "original.mp4"
    depth_mp4 = session_path / "depth.mp4"

    if not original_mp4.exists():
        if log_fn:
            log_fn(f"[VIEWER] No original.mp4 found in {session_path}\n")
        messagebox.showwarning("Missing File",
            f"original.mp4 not found in:\n{session_path}\n\nAssemble videos first.")
        return

    port = _start_http_server()

    # Build relative paths from BASE_DIR for the server URL
    rel_orig = original_mp4.relative_to(BASE_DIR).as_posix()
    params = f"original={quote(rel_orig)}"
    if depth_mp4.exists():
        rel_depth = depth_mp4.relative_to(BASE_DIR).as_posix()
        params += f"&depth={quote(rel_depth)}"

    url = f"http://127.0.0.1:{port}/viewer.html?{params}"
    if log_fn:
        log_fn(f"[VIEWER] Opening: {url}\n")
    webbrowser.open(url)

    # Launch the Tkinter remote control alongside the browser
    if VIEWER_REMOTE_PY.exists():
        try:
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            subprocess.Popen([PYTHON, str(VIEWER_REMOTE_PY)], creationflags=flags)
            if log_fn:
                log_fn("[VIEWER] Remote control launched (viewer_remote.py)\n")
        except Exception as e:
            if log_fn:
                log_fn(f"[VIEWER] Warning: could not launch remote control: {e}\n")
    else:
        if log_fn:
            log_fn("[VIEWER] viewer_remote.py not found — remote control skipped\n")


# ─────────────────────────────────────────────
#  Subprocess runner with live log output
# ─────────────────────────────────────────────
def run_subprocess(cmd: list, log_fn, done_fn=None, cwd=None):
    """Run a subprocess, piping stdout/stderr to log_fn. Calls done_fn when finished."""
    def _run():
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                errors='replace',
                bufsize=1,
                cwd=cwd or BASE_DIR,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            for line in proc.stdout:
                log_fn(line)
            proc.wait()
            rc = proc.returncode
            log_fn(f"[EXIT CODE {rc}]\n")
        except Exception as e:
            log_fn(f"[ERROR] {e}\n")
        finally:
            if done_fn:
                done_fn()
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


# ─────────────────────────────────────────────
#  Main Application
# ─────────────────────────────────────────────
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DISPLACE — Minecraft 3D Depth Pipeline")
        self.configure(bg="#1a1a2e")
        self.resizable(True, True)
        self.minsize(680, 600)

        # State
        self._capture_proc = None
        self._current_session: Path = None
        self._recording = False
        self._device_var = tk.StringVar(value="gpu")

        self._build_ui()
        self._refresh_session_name()
        # Defer dep check so window is fully painted first
        self.after(400, self._check_deps_on_startup)

    # ── UI construction ──────────────────────────────────────────────
    def _build_ui(self):
        PAD = dict(padx=12, pady=6)

        # ── Title bar ────────────────────────────────────────────────
        title_frame = tk.Frame(self, bg="#16213e")
        title_frame.pack(fill="x")
        tk.Label(title_frame, text="⬛  DISPLACE", font=("Consolas", 18, "bold"),
                 fg="#e94560", bg="#16213e").pack(side="left", padx=16, pady=10)
        tk.Label(title_frame, text="Minecraft → AI Depth → 3D Viewer",
                 font=("Consolas", 10), fg="#aaaacc", bg="#16213e").pack(side="left", pady=10)

        # ── Dependency warning banner (hidden by default) ─────────────
        self._dep_banner = tk.Frame(self, bg="#3d1a00", relief="flat")
        # Not packed yet — shown only when deps are missing
        self._dep_banner_label = tk.Label(
            self._dep_banner,
            text="⚠️  Missing packages detected — depth inference will fail",
            bg="#3d1a00", fg="#ffaa44", font=("Consolas", 9)
        )
        self._dep_banner_label.pack(side="left", padx=12, pady=6)
        tk.Button(
            self._dep_banner, text="⚡ Open Installer",
            command=self._open_installer,
            bg="#e94560", fg="white", activebackground="#c73450",
            font=("Consolas", 9, "bold"), relief="flat", padx=10, pady=4, cursor="hand2"
        ).pack(side="left", padx=6)

        # ── Inference device toggle ───────────────────────────────────
        dev_frame = tk.LabelFrame(self, text=" Inference Device ",
                                   bg="#1a1a2e", fg="#aaaacc", font=("Consolas", 9),
                                   bd=1, relief="groove")
        dev_frame.pack(fill="x", **PAD)

        tk.Radiobutton(dev_frame,
                       text="🖥  GPU  (CUDA — RTX 4070, recommended)",
                       variable=self._device_var, value="gpu",
                       bg="#1a1a2e", fg="#dde", selectcolor="#0f3460",
                       activebackground="#1a1a2e", font=("Consolas", 10),
                       cursor="hand2").pack(side="left", padx=(12, 20), pady=6)

        tk.Radiobutton(dev_frame,
                       text="💻  CPU  (slower, no CUDA needed)",
                       variable=self._device_var, value="cpu",
                       bg="#1a1a2e", fg="#dde", selectcolor="#0f3460",
                       activebackground="#1a1a2e", font=("Consolas", 10),
                       cursor="hand2").pack(side="left", padx=(0, 12), pady=6)

        # ── Session name row ─────────────────────────────────────────
        sess_frame = tk.LabelFrame(self, text=" Session Name ", bg="#1a1a2e",
                                   fg="#aaaacc", font=("Consolas", 9), bd=1, relief="groove")
        sess_frame.pack(fill="x", **PAD)

        self._session_var = tk.StringVar()
        tk.Label(sess_frame, text="Name:", bg="#1a1a2e", fg="#ccccdd",
                 font=("Consolas", 10)).pack(side="left", padx=(8, 4), pady=6)
        self._session_entry = tk.Entry(sess_frame, textvariable=self._session_var,
                                       font=("Consolas", 11), bg="#0f3460", fg="white",
                                       insertbackground="white", relief="flat", width=22)
        self._session_entry.pack(side="left", padx=4, pady=6)
        tk.Label(sess_frame, text="(auto-numbered to avoid duplicates)",
                 bg="#1a1a2e", fg="#666688", font=("Consolas", 8)).pack(side="left", padx=6)

        # ── Step 1: Record ───────────────────────────────────────────
        rec_frame = tk.LabelFrame(self, text=" Step 1 — Screen Capture (720p @ 24 FPS) ",
                                   bg="#1a1a2e", fg="#aaaacc", font=("Consolas", 9), bd=1, relief="groove")
        rec_frame.pack(fill="x", **PAD)

        btn_row = tk.Frame(rec_frame, bg="#1a1a2e")
        btn_row.pack(fill="x", padx=8, pady=8)

        self._rec_btn = self._make_btn(btn_row, "🔴  Record", self._on_record,
                                       bg="#c0392b", activecolor="#e74c3c")
        self._rec_btn.pack(side="left", padx=(0, 8))

        self._stop_btn = self._make_btn(btn_row, "⏹  Stop", self._on_stop,
                                        bg="#555577", activecolor="#7777aa")
        self._stop_btn.pack(side="left", padx=(0, 8))
        self._stop_btn.config(state="disabled")

        self._rec_status = tk.Label(rec_frame, text="Ready", bg="#1a1a2e",
                                    fg="#666688", font=("Consolas", 9))
        self._rec_status.pack(anchor="w", padx=10, pady=(0, 6))

        # ── Step 2: Process Depth ────────────────────────────────────
        depth_frame = tk.LabelFrame(self, text=" Step 2 — AI Depth Inference (ONNX / RTX 4070) ",
                                     bg="#1a1a2e", fg="#aaaacc", font=("Consolas", 9), bd=1, relief="groove")
        depth_frame.pack(fill="x", **PAD)

        d_btn_row = tk.Frame(depth_frame, bg="#1a1a2e")
        d_btn_row.pack(fill="x", padx=8, pady=8)

        self._depth_btn = self._make_btn(d_btn_row, "⚙️  Process Depth", self._on_process_depth,
                                          bg="#1a6b3c", activecolor="#27ae60")
        self._depth_btn.pack(side="left", padx=(0, 8))

        self._model_label = tk.Label(depth_frame, text=self._model_status(),
                                      bg="#1a1a2e", fg="#666688", font=("Consolas", 8))
        self._model_label.pack(anchor="w", padx=10, pady=(0, 6))

        # ── Debug: Test Single Image ─────────────────────────────────
        dbg_frame = tk.LabelFrame(self,
                                   text=" 🔬 Debug — Test Single Image (depth inference on one file) ",
                                   bg="#1a1a2e", fg="#aaaacc", font=("Consolas", 9), bd=1, relief="groove")
        dbg_frame.pack(fill="x", **PAD)

        dbg_btn_row = tk.Frame(dbg_frame, bg="#1a1a2e")
        dbg_btn_row.pack(fill="x", padx=8, pady=(8, 4))

        self._test_img_btn = self._make_btn(
            dbg_btn_row, "🖼️  Select Image & Test Depth",
            self._on_test_image, bg="#5d4037", activecolor="#795548")
        self._test_img_btn.pack(side="left", padx=(0, 10))

        self._test_img_label = tk.Label(
            dbg_frame, text="No image selected — pick any PNG/JPG/BMP to test the full pipeline",
            bg="#1a1a2e", fg="#666688", font=("Consolas", 8))
        self._test_img_label.pack(anchor="w", padx=10, pady=(0, 6))

        # ── Step 3: Assemble ─────────────────────────────────────────
        asm_frame = tk.LabelFrame(self, text=" Step 3 — Assemble Videos (PNG frames → MP4) ",
                                   bg="#1a1a2e", fg="#aaaacc", font=("Consolas", 9), bd=1, relief="groove")
        asm_frame.pack(fill="x", **PAD)

        a_btn_row = tk.Frame(asm_frame, bg="#1a1a2e")
        a_btn_row.pack(fill="x", padx=8, pady=8)

        self._asm_btn = self._make_btn(a_btn_row, "🎬  Assemble Videos", self._on_assemble,
                                        bg="#154360", activecolor="#1a5276")
        self._asm_btn.pack(side="left")

        # ── Step 4: View ─────────────────────────────────────────────
        view_frame = tk.LabelFrame(self, text=" Step 4 — 3D Viewer ",
                                    bg="#1a1a2e", fg="#aaaacc", font=("Consolas", 9), bd=1, relief="groove")
        view_frame.pack(fill="x", **PAD)

        v_btn_row = tk.Frame(view_frame, bg="#1a1a2e")
        v_btn_row.pack(fill="x", padx=8, pady=8)

        self._view_btn = self._make_btn(v_btn_row, "🌐  Open 3D Viewer (current session)",
                                         self._on_open_viewer, bg="#4a235a", activecolor="#6c3483")
        self._view_btn.pack(side="left", padx=(0, 8))

        self._browse_btn = self._make_btn(v_btn_row, "📁  Browse & Open",
                                           self._on_browse_open, bg="#2e4057", activecolor="#3d566e")
        self._browse_btn.pack(side="left")

        # ── Log window ───────────────────────────────────────────────
        log_frame = tk.LabelFrame(self, text=" Log ", bg="#1a1a2e", fg="#aaaacc",
                                   font=("Consolas", 9), bd=1, relief="groove")
        log_frame.pack(fill="both", expand=True, **PAD)

        log_btn_row = tk.Frame(log_frame, bg="#1a1a2e")
        log_btn_row.pack(fill="x", padx=4, pady=(4, 0))
        self._make_btn(log_btn_row, "Clear Log", self._clear_log,
                        bg="#333355", activecolor="#444466", small=True).pack(side="right", padx=(0, 4))
        self._make_btn(log_btn_row, "📋 Copy Log", self._copy_log,
                        bg="#333355", activecolor="#444466", small=True).pack(side="right", padx=(0, 4))

        self._log = scrolledtext.ScrolledText(
            log_frame, bg="#0d0d1a", fg="#00ff88", font=("Consolas", 9),
            relief="flat", state="disabled", wrap="word"
        )
        self._log.pack(fill="both", expand=True, padx=6, pady=6)

        # ── Bottom status bar ────────────────────────────────────────
        self._statusbar = tk.Label(self, text="Ready — select a session name and press Record",
                                   bg="#0f0f1e", fg="#666688", font=("Consolas", 8), anchor="w")
        self._statusbar.pack(fill="x", side="bottom", padx=8, pady=2)

    def _make_btn(self, parent, text, cmd, bg="#333355", activecolor="#444477", small=False):
        font = ("Consolas", 8) if small else ("Consolas", 10, "bold")
        pad = (6, 3) if small else (14, 7)
        b = tk.Button(parent, text=text, command=cmd, bg=bg, fg="white",
                      activebackground=activecolor, activeforeground="white",
                      font=font, padx=pad[0], pady=pad[1], relief="flat",
                      cursor="hand2", bd=0)
        return b

    # ── Helpers ──────────────────────────────────────────────────────
    # ── Startup dep check ─────────────────────────────────────────────
    def _check_deps_on_startup(self):
        """
        Run on startup. If ANY dependency is missing, show the banner AND
        automatically launch install_deps.py so all fix dialogs open at once.
        Only auto-launches once per session.
        """
        missing = _missing_packages()
        model_missing = not (BASE_DIR / "depth_anything_small.onnx").exists()

        if missing or model_missing:
            parts = [pip for _, pip in missing]
            if model_missing:
                parts.append("depth_anything_small.onnx")
            names = ", ".join(parts)
            self._dep_banner_label.config(
                text=f"⚠️  Missing: {names} — installer opening…"
            )
            self._dep_banner.pack(fill="x", after=self.winfo_children()[0])
            self._log_msg(f"[DEPS] Missing: {names}\n")
            self._log_msg("[DEPS] Launching full installer automatically…\n")
            # Auto-launch installer once per session
            if not getattr(self, "_installer_launched", False):
                self._installer_launched = True
                self.after(600, self._open_installer)
        else:
            self._dep_banner.pack_forget()
            self._log_msg("[DEPS] ✅ All dependencies OK\n")

    def _open_installer(self):
        """Launch the full dependency installer GUI (install_deps.py)."""
        if INSTALL_SCRIPT.exists():
            try:
                flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
                subprocess.Popen([PYTHON, str(INSTALL_SCRIPT)], creationflags=flags)
                self._log_msg("[DEPS] Installer launched — complete all steps then re-run launcher.\n")
            except Exception as e:
                messagebox.showerror("Installer Error",
                    f"Failed to launch install_deps.py:\n{e}\n\n"
                    f"Run manually:\n{PYTHON} {INSTALL_SCRIPT}")
        else:
            messagebox.showerror("Not Found",
                f"install_deps.py not found at:\n{INSTALL_SCRIPT}\n\n"
                "Re-download or restore the file from the project.")

    def _model_status(self) -> str:
        if MODEL_PATH.exists():
            size_mb = MODEL_PATH.stat().st_size / 1_048_576
            return f"✅ Model found: {MODEL_PATH.name} ({size_mb:.1f} MB)"
        return f"⚠️  Model not found: {MODEL_PATH.name} — run download_model.py first"

    def _refresh_session_name(self):
        self._session_var.set(next_session_name("session"))

    def _log_msg(self, msg: str):
        """Thread-safe log append."""
        def _do():
            self._log.config(state="normal")
            self._log.insert("end", msg)
            self._log.see("end")
            self._log.config(state="disabled")
        self.after(0, _do)

    def _set_status(self, msg: str):
        self.after(0, lambda: self._statusbar.config(text=msg))

    def _clear_log(self):
        self._log.config(state="normal")
        self._log.delete("1.0", "end")
        self._log.config(state="disabled")

    def _copy_log(self):
        text = self._log.get("1.0", "end").strip()
        self.clipboard_clear()
        self.clipboard_append(text)
        self._set_status("Log copied to clipboard")

    def _get_or_create_session(self) -> Path:
        """Return current session path, creating it with a unique name if needed."""
        if self._current_session and self._current_session.exists():
            return self._current_session
        raw = self._session_var.get()
        path = unique_session_path(raw)
        path.mkdir(parents=True, exist_ok=True)
        self._current_session = path
        # Update entry to show actual name used
        self.after(0, lambda: self._session_var.set(path.name))
        self._log_msg(f"[SESSION] Created: {path}\n")
        return path

    # ── Record / Stop ─────────────────────────────────────────────────
    def _on_record(self):
        if self._recording:
            return

        session = self._get_or_create_session()
        model_arg = str(MODEL_PATH) if MODEL_PATH.exists() else None
        cmd = [
            PYTHON, str(CAPTURE_PY),
            "--fps", "24",
            "--duration", "0",   # indefinite
            "--output", str(session),
        ]
        cmd += ["--device", self._device_var.get()]
        if model_arg:
            cmd += ["--model", model_arg]
        else:
            cmd += ["--no-depth"]

        self._recording = True
        self._rec_btn.config(state="disabled")
        self._stop_btn.config(state="normal", bg="#e74c3c")
        self._rec_status.config(text="🔴 Recording…", fg="#e74c3c")
        self._set_status(f"Recording → {session.name}")
        self._log_msg(f"[RECORD] Starting capture → {session}\n")

        # Frame counter updater
        self._frame_count = 0
        self._frame_update_job = self.after(1000, self._poll_frame_count)

        def on_done():
            self._recording = False
            self.after(0, self._on_capture_done)

        self._capture_thread = run_subprocess(cmd, self._log_msg, done_fn=on_done)

    def _poll_frame_count(self):
        """Update rec_status with live frame count from session frames/ dir."""
        if not self._recording:
            return
        if self._current_session:
            frames_dir = self._current_session / "frames"
            count = len(list(frames_dir.glob("frame_*.png"))) if frames_dir.exists() else 0
            secs = count // 24
            self.after(0, lambda c=count, s=secs: self._rec_status.config(
                text=f"🔴 Recording… {c} frames ({s}s @ 24fps)", fg="#e74c3c"))
        self._frame_update_job = self.after(1000, self._poll_frame_count)

    def _on_stop(self):
        if not self._recording or not self._current_session:
            return
        # Signal capture_pipeline.py via stop file
        stop_file = self._current_session / ".stop_capture"
        stop_file.touch()
        self._log_msg("[RECORD] Stop signal sent — waiting for capture to finish…\n")
        self._set_status("Stopping capture…")
        self._stop_btn.config(state="disabled", bg="#555577")
        self._rec_status.config(text="⏳ Stopping…", fg="#f39c12")
        if hasattr(self, "_frame_update_job"):
            self.after_cancel(self._frame_update_job)

    def _on_capture_done(self):
        self._rec_btn.config(state="normal")
        self._stop_btn.config(state="disabled", bg="#555577")
        self._rec_status.config(text="✅ Capture complete", fg="#2ecc71")
        self._set_status(f"Capture complete — {self._current_session.name}")
        self._log_msg(f"[RECORD] Capture finished: {self._current_session}\n")
        # Pre-fill next session name for next recording
        raw_base = re.match(r"^(.*?)_\d+$", self._current_session.name)
        base = raw_base.group(1) if raw_base else "session"
        self._session_var.set(next_session_name(base))
        self._current_session = None   # reset so next Record creates a new one

    # ── Process Depth ─────────────────────────────────────────────────
    def _on_process_depth(self):
        # Let user pick a session if no current one
        session = self._pick_session_for_step("depth inference",
                                               lambda p: (p / "frames").exists())
        if not session:
            return
        if not MODEL_PATH.exists():
            messagebox.showerror("Model Missing",
                f"ONNX model not found:\n{MODEL_PATH}\n\nRun download_model.py first.")
            return

        in_dir = session / "frames"
        out_dir = session / "depth_frames"
        cmd = [
            PYTHON, str(PROCESS_PY),
            "--input", str(in_dir),
            "--output", str(out_dir),
            "--model", str(MODEL_PATH),
            "--device", self._device_var.get(),
        ]
        self._depth_btn.config(state="disabled")
        self._log_msg(f"[DEPTH] Processing frames in {session}\n")
        self._set_status(f"Running depth inference on {session.name}…")

        def on_done():
            self.after(0, lambda: self._depth_btn.config(state="normal"))
            self._set_status(f"Depth inference complete — {session.name}")
            self._log_msg("[DEPTH] Done.\n")

        run_subprocess(cmd, self._log_msg, done_fn=on_done)

    # ── Assemble Videos ───────────────────────────────────────────────
    def _on_assemble(self):
        session = self._pick_session_for_step("video assembly",
                                               lambda p: (p / "frames").exists())
        if not session:
            return

        cmd = [
            PYTHON, str(ASSEMBLE_PY),
            "--session", str(session),
            "--fps", "24",
        ]
        self._asm_btn.config(state="disabled")
        self._log_msg(f"[ASSEMBLE] Building MP4s for {session}\n")
        self._set_status(f"Assembling videos for {session.name}…")

        def on_done():
            self.after(0, lambda: self._asm_btn.config(state="normal"))
            self._set_status(f"Assembly complete — {session.name}")
            self._log_msg("[ASSEMBLE] Done.\n")
            # Offer to open viewer
            if messagebox.askyesno("Open Viewer?",
                    f"Videos assembled for {session.name}.\nOpen the 3D viewer now?"):
                open_viewer_for_session(session, self._log_msg)

        run_subprocess(cmd, self._log_msg, done_fn=on_done)

    # ── Open Viewer (current session) ─────────────────────────────────
    def _on_open_viewer(self):
        session = self._pick_session_for_step("viewing",
                                               lambda p: (p / "original.mp4").exists())
        if not session:
            return
        open_viewer_for_session(session, self._log_msg)

    # ── Test Single Image ─────────────────────────────────────────────
    def _on_test_image(self):
        """Open file dialog, run test_single_image.py on selection, stream output to log."""
        if not MODEL_PATH.exists():
            messagebox.showerror("Model Missing",
                f"ONNX model not found:\n{MODEL_PATH}\n\nRun install_deps.py first.")
            return
        if not TEST_PY.exists():
            messagebox.showerror("Script Missing",
                f"test_single_image.py not found at:\n{TEST_PY}")
            return

        filepath = filedialog.askopenfilename(
            title="Select an image to test depth inference",
            initialdir=str(BASE_DIR),
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp *.webp *.tiff *.tif"),
                ("PNG", "*.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("BMP", "*.bmp"),
                ("All Files", "*.*"),
            ]
        )
        if not filepath:
            return

        img_path = Path(filepath)
        short_name = img_path.name
        self.after(0, lambda: self._test_img_label.config(
            text=f"Testing: {short_name}  →  {img_path.parent}",
            fg="#f39c12"))

        cmd = [
            PYTHON, str(TEST_PY),
            "--input", str(img_path),
            "--model", str(MODEL_PATH),
            "--device", self._device_var.get(),
        ]

        # Delete stale DEBUG files so a failed run can't leave old images behind
        for _stale in [BASE_DIR / "DEBUG_color.png", BASE_DIR / "DEBUG_depth.png"]:
            try:
                _stale.unlink()
                self._log_msg(f"[TEST] Removed stale {_stale.name}\n")
            except FileNotFoundError:
                pass

        self._test_img_btn.config(state="disabled")
        self._log_msg(f"[TEST] Running depth test on: {img_path}\n")
        self._set_status(f"Testing depth inference on {short_name}…")

        def on_done():
            debug_color = BASE_DIR / "DEBUG_color.png"
            debug_depth = BASE_DIR / "DEBUG_depth.png"
            self.after(0, lambda: self._test_img_btn.config(state="normal"))

            # Only open viewer if DEBUG images were actually written by the script
            if debug_color.exists() and debug_depth.exists():
                self.after(0, lambda: self._test_img_label.config(
                    text=f"Done: {short_name} → DEBUG_color.png + DEBUG_depth.png",
                    fg="#2ecc71"))
                self._set_status(f"Test complete — opening 3D preview…")
                self._log_msg(f"[TEST] DEBUG Color : {debug_color}\n")
                self._log_msg(f"[TEST] DEBUG Depth : {debug_depth}\n")
                # Launch the native desktop 3D viewer instead of a browser tab
                viewer_script = BASE_DIR / "debug_viewer_3d.py"
                if viewer_script.exists():
                    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
                    subprocess.Popen(
                        [PYTHON, str(viewer_script),
                         "--color", str(debug_color),
                         "--depth", str(debug_depth)],
                        creationflags=flags,
                    )
                    self._log_msg("[TEST] Launched desktop 3D viewer (debug_viewer_3d.py)\n")
                else:
                    self._log_msg("[TEST] debug_viewer_3d.py not found — skipping 3D preview\n")
            else:
                self.after(0, lambda: self._test_img_label.config(
                    text=f"Test FAILED — check log for errors",
                    fg="#e74c3c"))
                self._set_status("Test failed — see log")
                self._log_msg(
                    "[TEST] ERROR: DEBUG_color.png / DEBUG_depth.png not found — "
                    "inference script may have crashed. Check log above.\n"
                )

        run_subprocess(cmd, self._log_msg, done_fn=on_done)

    # ── Browse & Open ─────────────────────────────────────────────────
    def _on_browse_open(self):
        initial = str(SESSIONS_DIR)
        filepath = filedialog.askopenfilename(
            title="Select original.mp4 (or any color video)",
            initialdir=initial,
            filetypes=[("MP4 Video", "*.mp4"), ("All Video", "*.mp4 *.mkv *.avi"), ("All Files", "*.*")]
        )
        if not filepath:
            return

        orig = Path(filepath)
        session_dir = orig.parent

        # Try to auto-find a matching depth.mp4 beside it
        depth = session_dir / "depth.mp4"

        port = _start_http_server()
        try:
            rel_orig = orig.relative_to(BASE_DIR).as_posix()
            params = f"original={quote(rel_orig)}"
            if depth.exists():
                rel_depth = depth.relative_to(BASE_DIR).as_posix()
                params += f"&depth={quote(rel_depth)}"
        except ValueError:
            # File is outside BASE_DIR — fall back to viewer without auto-load
            messagebox.showinfo("File Location",
                "Selected file is outside the project folder.\n"
                "The viewer will open — use drag-and-drop to load the files manually.")
            webbrowser.open(f"http://127.0.0.1:{port}/viewer.html")
            return

        url = f"http://127.0.0.1:{port}/viewer.html?{params}"
        self._log_msg(f"[VIEWER] Opening: {url}\n")
        webbrowser.open(url)

    # ── Session picker helper ─────────────────────────────────────────
    def _pick_session_for_step(self, step_name: str, has_data_fn) -> Path:
        """
        Returns a session path. If _current_session is set and has required data,
        use it. Otherwise, show a folder-picker dialog.
        """
        if self._current_session and self._current_session.exists():
            if has_data_fn(self._current_session):
                return self._current_session

        # Try sessions that have the required data
        candidates = sorted(
            [d for d in SESSIONS_DIR.iterdir() if d.is_dir() and has_data_fn(d)],
            key=lambda d: d.stat().st_mtime, reverse=True
        )

        if not candidates:
            messagebox.showinfo("No Sessions Found",
                f"No sessions with data for {step_name} were found in:\n{SESSIONS_DIR}\n\n"
                "Record something first, or use Browse & Open.")
            return None

        if len(candidates) == 1:
            return candidates[0]

        # Show a picker dialog
        return self._session_picker_dialog(candidates, step_name)

    def _session_picker_dialog(self, candidates: list, step_name: str) -> Path:
        """Simple dialog to choose from available sessions."""
        dlg = tk.Toplevel(self)
        dlg.title(f"Choose Session for {step_name.title()}")
        dlg.configure(bg="#1a1a2e")
        dlg.grab_set()
        dlg.resizable(False, False)

        tk.Label(dlg, text=f"Choose a session for {step_name}:",
                 bg="#1a1a2e", fg="#ccccdd", font=("Consolas", 10)).pack(padx=16, pady=(12, 4))

        chosen = tk.StringVar(value=str(candidates[0]))
        lb_frame = tk.Frame(dlg, bg="#1a1a2e")
        lb_frame.pack(padx=16, pady=4)

        lb = tk.Listbox(lb_frame, bg="#0f3460", fg="white", font=("Consolas", 10),
                        selectbackground="#e94560", relief="flat", width=40,
                        height=min(len(candidates), 10))
        lb.pack(side="left", fill="both")
        sb = tk.Scrollbar(lb_frame, command=lb.yview)
        sb.pack(side="right", fill="y")
        lb.config(yscrollcommand=sb.set)

        for c in candidates:
            lb.insert("end", c.name)
        lb.select_set(0)

        result = [None]

        def on_ok():
            sel = lb.curselection()
            if sel:
                result[0] = candidates[sel[0]]
            dlg.destroy()

        def on_cancel():
            dlg.destroy()

        btn_row = tk.Frame(dlg, bg="#1a1a2e")
        btn_row.pack(pady=10)
        tk.Button(btn_row, text="Select", command=on_ok, bg="#e94560", fg="white",
                  font=("Consolas", 10), relief="flat", padx=14, pady=6).pack(side="left", padx=6)
        tk.Button(btn_row, text="Cancel", command=on_cancel, bg="#333355", fg="white",
                  font=("Consolas", 10), relief="flat", padx=14, pady=6).pack(side="left", padx=6)

        self.wait_window(dlg)
        return result[0]


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()
