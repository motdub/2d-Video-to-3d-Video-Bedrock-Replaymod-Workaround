#!/usr/bin/env python
"""
DISPLACE — USE EDITION 2  |  Dependency Installer & System Health Checker
==========================================================================
Checks and fixes everything needed to run the 3D Video Depth Pipeline:
  • Python packages (numpy, Pillow, onnxruntime-gpu / onnxruntime)
  • GPU / CUDA availability for fast depth inference
  • ffmpeg for video frame extraction
  • AI model file (depth_anything_small.onnx) in the project root
  • Full path & access check — confirms every file is reachable from
    the USE EDITION 2 directory with no permission issues
"""

import ctypes
import importlib
import platform
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
import tkinter.scrolledtext as scrolledtext
import tkinter.ttk as ttk
import urllib.request
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
#  Paths
# ─────────────────────────────────────────────────────────────────────────────
PYTHON      = sys.executable
PY_VER      = f"{sys.version_info.major}.{sys.version_info.minor}"
HERE        = Path(__file__).parent.resolve()    # …/USE EDITION 2/
ROOT        = HERE.parent                         # …/DISPLACE-MINECRAFT/
FFMPEG_DIR  = ROOT / "ffmpeg_temp"
MODEL_PATH  = ROOT / "depth_anything_small.onnx"  # shared with parent project

# USE EDITION 2 files that must exist
UE2_FILES = {
    "app.py":          HERE / "app.py",
    "process_video.py":HERE / "process_video.py",
    "viewer3d.html":   HERE / "viewer3d.html",
}

HTTP_PORT   = 8765

# ─────────────────────────────────────────────────────────────────────────────
#  Python packages required by USE EDITION 2 only
# ─────────────────────────────────────────────────────────────────────────────
# (import_name, pip_package, friendly_description)
PY_PACKAGES = [
    ("PIL",    "Pillow",  "Image processing (resize, open, save)"),
    ("numpy",  "numpy",   "Numerical arrays for depth inference"),
]

ONNX_IMPORT  = "onnxruntime"
ONNX_GPU_PKG = "onnxruntime-gpu"
ONNX_CPU_PKG = "onnxruntime"

# Model download mirrors (tried in order)
MODEL_URLS = [
    ("GitHub fabio-sim/Depth-Anything-ONNX (primary)",
     "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits.onnx"),
    ("HuggingFace mirror",
     "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.onnx"),
]

FFMPEG_URLS = [
    ("gyan.dev (Windows essentials build)",
     "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"),
    ("BtbN GitHub Releases",
     "https://github.com/BtbN/FFmpeg-Builds/releases"),
    ("FFmpeg official download page",
     "https://ffmpeg.org/download.html"),
]

CUDA_URLS = [
    ("NVIDIA CUDA Toolkit (latest)",       "https://developer.nvidia.com/cuda-downloads"),
    ("NVIDIA cuDNN (optional, for speed)", "https://developer.nvidia.com/cudnn"),
    ("NVIDIA Driver Downloads",            "https://www.nvidia.com/en-us/geforce/drivers/"),
]


# ─────────────────────────────────────────────────────────────────────────────
#  Utility helpers
# ─────────────────────────────────────────────────────────────────────────────
def _pkg_ok(import_name: str) -> bool:
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        return False


def _onnx_cuda_available() -> bool:
    try:
        import onnxruntime as ort
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def _nvidia_smi_ok() -> tuple:
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=8)
        return r.returncode == 0, r.stdout.strip()
    except FileNotFoundError:
        return False, "nvidia-smi not found"
    except Exception as e:
        return False, str(e)


def _ffmpeg_in_path() -> bool:
    return shutil.which("ffmpeg") is not None


def _ffmpeg_path() -> str | None:
    """Returns a working ffmpeg command string, or None."""
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    for p in [
        FFMPEG_DIR / "ffmpeg.exe",
        FFMPEG_DIR / "bin" / "ffmpeg.exe",
        ROOT / "ffmpeg.exe",
    ]:
        if p.exists():
            return str(p)
    return None


def _ffmpeg_bin_dir() -> Path | None:
    for p in [FFMPEG_DIR / "ffmpeg.exe", FFMPEG_DIR / "bin" / "ffmpeg.exe"]:
        if p.exists():
            return p.parent
    return None


def _add_to_user_path(directory: str) -> tuple:
    if platform.system() != "Windows":
        return False, "Only supported on Windows"
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                             "Environment", 0,
                             winreg.KEY_READ | winreg.KEY_WRITE)
        try:
            cur, _ = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            cur = ""
        if directory.lower() in cur.lower():
            winreg.CloseKey(key)
            return True, "Already in user PATH"
        new_path = (cur + ";" + directory).lstrip(";")
        winreg.SetValueEx(key, "Path", 0, winreg.REG_EXPAND_SZ, new_path)
        winreg.CloseKey(key)
        HWND_BROADCAST   = 0xFFFF
        WM_SETTINGCHANGE = 0x001A
        ctypes.windll.user32.SendMessageTimeoutW(
            HWND_BROADCAST, WM_SETTINGCHANGE, 0, "Environment", 2, 5000, None)
        return True, f"Added to user PATH: {directory}"
    except Exception as e:
        return False, str(e)


def _pip_install(pkg: str) -> tuple:
    try:
        r = subprocess.run(
            [PYTHON, "-m", "pip", "install", "--upgrade"] + pkg.split(),
            capture_output=True, text=True, timeout=300)
        return r.returncode == 0, r.stdout + r.stderr
    except Exception as e:
        return False, str(e)


def _download_file(url: str, dest: Path, progress_fn=None) -> tuple:
    try:
        def _reporthook(count, block_size, total_size):
            if total_size > 0 and progress_fn:
                pct = min(100, int(count * block_size * 100 / total_size))
                progress_fn(pct)
        urllib.request.urlretrieve(url, str(dest), reporthook=_reporthook)
        if progress_fn:
            progress_fn(100)
        return True, str(dest)
    except Exception as e:
        return False, str(e)


# ─────────────────────────────────────────────────────────────────────────────
#  Palette
# ─────────────────────────────────────────────────────────────────────────────
BG   = "#0d0d1a"
BG2  = "#13132a"
BG3  = "#1e1e3a"
FG   = "#d0d0ee"
RED  = "#e94560"
GRN  = "#2ecc71"
ORG  = "#f39c12"
DIM  = "#6666aa"
BLUE = "#5588ff"


# ─────────────────────────────────────────────────────────────────────────────
#  Popup helpers
# ─────────────────────────────────────────────────────────────────────────────
def _copy_to_clipboard(root, text: str):
    root.clipboard_clear()
    root.clipboard_append(text)


def show_powershell_popup(parent, title: str, description: str, commands: list):
    dlg = tk.Toplevel(parent)
    dlg.title(title)
    dlg.configure(bg=BG)
    dlg.grab_set()
    dlg.resizable(True, False)
    dlg.minsize(620, 300)

    tk.Label(dlg, text="⚠️  Action Required", font=("Consolas", 13, "bold"),
             fg=ORG, bg=BG).pack(padx=16, pady=(14, 4))
    tk.Label(dlg, text=description, font=("Consolas", 9), fg=FG, bg=BG,
             wraplength=580, justify="left").pack(padx=16, pady=(0, 8))

    for i, cmd in enumerate(commands, 1):
        frame = tk.LabelFrame(dlg, text=f" Command {i} ", bg=BG, fg=DIM,
                              font=("Consolas", 8), bd=1, relief="groove")
        frame.pack(fill="x", padx=14, pady=4)
        txt = tk.Text(frame, bg="#070712", fg="#00ff88", font=("Consolas", 9),
                      height=max(2, cmd.count("\n") + 2), relief="flat", wrap="word")
        txt.insert("1.0", cmd)
        txt.config(state="disabled")
        txt.pack(fill="x", padx=6, pady=6)
        tk.Button(frame, text="📋  Copy", bg=BG3, fg=FG, relief="flat",
                  font=("Consolas", 9), cursor="hand2", padx=8, pady=3,
                  command=lambda c=cmd: _copy_to_clipboard(dlg, c)).pack(
                  anchor="e", padx=6, pady=(0, 6))

    tk.Label(dlg, text="Run the above in PowerShell as Administrator, then click Re-check.",
             font=("Consolas", 9, "italic"), fg=DIM, bg=BG).pack(padx=16, pady=(4, 4))
    tk.Button(dlg, text="OK — Got It", command=dlg.destroy,
              bg=RED, fg="white", relief="flat", font=("Consolas", 10, "bold"),
              padx=18, pady=7, cursor="hand2").pack(pady=(6, 14))


def show_download_popup(parent, filename: str, target_folder: str,
                        urls: list, extra_note: str = ""):
    import webbrowser
    dlg = tk.Toplevel(parent)
    dlg.title(f"Manual Download — {filename}")
    dlg.configure(bg=BG)
    dlg.grab_set()
    dlg.resizable(True, False)
    dlg.minsize(660, 340)

    tk.Label(dlg, text="📥  Manual Download Required",
             font=("Consolas", 13, "bold"), fg=RED, bg=BG).pack(padx=16, pady=(14, 4))
    tk.Label(dlg, text=f"File needed:  {filename}",
             font=("Consolas", 10, "bold"), fg=FG, bg=BG).pack(padx=16, anchor="w")
    tk.Label(dlg, text=f"Place in:  {target_folder}",
             font=("Consolas", 9), fg=ORG, bg=BG).pack(padx=16, anchor="w", pady=(2, 8))

    pf = tk.Frame(dlg, bg=BG)
    pf.pack(fill="x", padx=14, pady=(0, 8))
    pe = tk.Entry(pf, bg="#070712", fg="#00ff88", font=("Consolas", 9),
                  relief="flat", readonlybackground="#070712")
    pe.insert(0, target_folder)
    pe.config(state="readonly")
    pe.pack(side="left", fill="x", expand=True)
    tk.Button(pf, text="📋", bg=BG3, fg=FG, relief="flat", font=("Consolas", 9),
              cursor="hand2", padx=6,
              command=lambda: _copy_to_clipboard(dlg, target_folder)).pack(side="left", padx=4)

    tk.Label(dlg, text="Download sources:", font=("Consolas", 9, "bold"),
             fg=DIM, bg=BG).pack(padx=16, anchor="w")

    for label, url in urls:
        row = tk.Frame(dlg, bg=BG)
        row.pack(fill="x", padx=14, pady=2)
        tk.Label(row, text=f"• {label}:", font=("Consolas", 9), fg=FG, bg=BG,
                 width=38, anchor="w").pack(side="left")
        link = tk.Label(row, text=url, font=("Consolas", 9), fg=BLUE, bg=BG, cursor="hand2")
        link.pack(side="left")
        link.bind("<Button-1>", lambda e, u=url: webbrowser.open(u))
        tk.Button(row, text="Open", bg=BG3, fg=FG, relief="flat", font=("Consolas", 8),
                  cursor="hand2", padx=5, command=lambda u=url: webbrowser.open(u)).pack(
                  side="left", padx=4)

    if extra_note:
        tk.Label(dlg, text=extra_note, font=("Consolas", 9, "italic"),
                 fg=DIM, bg=BG, wraplength=600, justify="left").pack(padx=16, pady=(8, 2))

    tk.Button(dlg, text="OK", command=dlg.destroy, bg=BG3, fg=FG, relief="flat",
              font=("Consolas", 10, "bold"), padx=18, pady=7, cursor="hand2").pack(pady=(10, 14))


# ─────────────────────────────────────────────────────────────────────────────
#  Main Installer Window
# ─────────────────────────────────────────────────────────────────────────────
class InstallerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DISPLACE — USE EDITION 2 — Dependency Installer")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(740, 860)

        self._use_gpu  = tk.BooleanVar(value=True)
        self._status   = {}   # key → (icon_label, status_label)
        self._issues   = []
        self._model_progress_var = tk.DoubleVar(value=0)

        self._build_ui()
        self.after(300, self._run_all_checks)

        self.update_idletasks()
        w, h = self.winfo_width(), self.winfo_height()
        x = (self.winfo_screenwidth()  - w) // 2
        y = (self.winfo_screenheight() - h) // 2
        self.geometry(f"+{x}+{y}")

    # ─────────────────────────────────────────────────────────────────────────
    #  Build UI
    # ─────────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        PAD = dict(padx=12, pady=5)

        # Header
        hdr = tk.Frame(self, bg=BG2)
        hdr.pack(fill="x")
        tk.Label(hdr, text="⬛  DISPLACE — USE EDITION 2  |  System Check & Installer",
                 font=("Consolas", 13, "bold"), fg=RED, bg=BG2).pack(
                 side="left", padx=16, pady=10)

        # Device selector
        dev = tk.LabelFrame(self, text=" Inference Device (onnxruntime) ",
                             bg=BG, fg=DIM, font=("Consolas", 9), bd=1, relief="groove")
        dev.pack(fill="x", **PAD)
        tk.Radiobutton(dev, text="🖥  GPU — onnxruntime-gpu + CUDA  (RTX card, recommended for speed)",
                       variable=self._use_gpu, value=True,
                       bg=BG, fg=FG, selectcolor=BG3, activebackground=BG,
                       font=("Consolas", 10), cursor="hand2").pack(anchor="w", padx=12, pady=(8, 2))
        tk.Radiobutton(dev, text="💻  CPU — onnxruntime  (slower, no CUDA required)",
                       variable=self._use_gpu, value=False,
                       bg=BG, fg=FG, selectcolor=BG3, activebackground=BG,
                       font=("Consolas", 10), cursor="hand2").pack(anchor="w", padx=12, pady=(2, 8))

        # ── Status sections ───────────────────────────────────────────────────
        self._make_section("System & PATH", [
            ("ffmpeg",       "ffmpeg (video frame extraction)"),
            ("python_path",  "Python in system PATH"),
        ], PAD)

        self._make_section("GPU & CUDA", [
            ("nvidia_driver",  "NVIDIA GPU driver (nvidia-smi)"),
            ("cuda_runtime",   "CUDA execution provider in onnxruntime"),
        ], PAD)

        self._make_section("Python Packages (USE EDITION 2)", [
            ("Pillow",       "Pillow — image open / resize / save"),
            ("numpy",        "numpy — depth array processing"),
            ("onnxruntime",  "onnxruntime — AI depth inference"),
        ], PAD)

        self._make_section("AI Model File", [
            ("model_file",   f"depth_anything_small.onnx  ({ROOT})"),
        ], PAD)

        self._make_section("USE EDITION 2 — File & Path Access Check", [
            ("file_app",         "app.py  (GUI launcher)"),
            ("file_process",     "process_video.py  (pipeline)"),
            ("file_viewer",      "viewer3d.html  (3D viewer)"),
            ("model_readable",   "ONNX model readable from USE EDITION 2/"),
            ("model_loadable",   "ONNX model loadable by onnxruntime"),
            ("output_writable",  "output/ directory writable"),
            ("ffmpeg_callable",  "ffmpeg callable as subprocess"),
            ("imports_ok",       "Python imports (numpy, PIL, onnxruntime)"),
            ("port_free",        f"Port {HTTP_PORT} available for HTTP server"),
        ], PAD)

        # Model download progress bar
        self._prog_frame = tk.Frame(self, bg=BG)
        self._prog_frame.pack(fill="x", padx=12, pady=(0, 4))
        tk.Label(self._prog_frame, text="Model download:",
                 bg=BG, fg=DIM, font=("Consolas", 9)).pack(side="left", padx=(0, 6))

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Red.Horizontal.TProgressbar",
                        troughcolor=BG3, background=RED, darkcolor=RED,
                        lightcolor="#ff6680", bordercolor=BG, thickness=8)
        self._prog_bar = ttk.Progressbar(self._prog_frame,
                                          style="Red.Horizontal.TProgressbar",
                                          variable=self._model_progress_var,
                                          maximum=100, length=300)
        self._prog_bar.pack(side="left")
        self._prog_label = tk.Label(self._prog_frame, text="",
                                    bg=BG, fg=DIM, font=("Consolas", 9))
        self._prog_label.pack(side="left", padx=6)
        self._prog_frame.pack_forget()

        # Buttons
        btn_row = tk.Frame(self, bg=BG)
        btn_row.pack(fill="x", padx=12, pady=8)

        self._fix_btn = tk.Button(btn_row, text="⚡  Fix All (Install / Configure)",
                                   command=self._on_fix_all,
                                   bg=RED, fg="white", activebackground="#c73450",
                                   font=("Consolas", 11, "bold"), relief="flat",
                                   padx=16, pady=8, cursor="hand2")
        self._fix_btn.pack(side="left", padx=(0, 10))

        self._recheck_btn = tk.Button(btn_row, text="🔄  Re-check",
                                       command=self._run_all_checks,
                                       bg="#1a6b3c", fg="white",
                                       font=("Consolas", 10), relief="flat",
                                       padx=12, pady=8, cursor="hand2")
        self._recheck_btn.pack(side="left")

        tk.Button(btn_row, text="✅  Close", command=self.destroy,
                  bg=BG3, fg=FG, relief="flat", font=("Consolas", 10),
                  padx=12, pady=8, cursor="hand2").pack(side="right")

        # Log
        lf = tk.LabelFrame(self, text=" Log ", bg=BG, fg=DIM,
                            font=("Consolas", 9), bd=1, relief="groove")
        lf.pack(fill="both", expand=True, padx=12, pady=(4, 10))
        self._log = scrolledtext.ScrolledText(
            lf, bg="#070712", fg="#00ff88", font=("Consolas", 9),
            relief="flat", state="disabled", wrap="word", height=9)
        self._log.pack(fill="both", expand=True, padx=6, pady=(6, 2))

        log_btn_row = tk.Frame(lf, bg=BG)
        log_btn_row.pack(fill="x", padx=6, pady=(0, 6))
        tk.Button(log_btn_row, text="📋  Copy Log", command=self._copy_log,
                  bg=BG3, fg=FG, relief="flat", font=("Consolas", 9),
                  padx=10, pady=4, cursor="hand2").pack(side="left", padx=(0, 6))
        tk.Button(log_btn_row, text="🗑  Clear", command=self._clear_log,
                  bg=BG2, fg=DIM, relief="flat", font=("Consolas", 9),
                  padx=10, pady=4, cursor="hand2").pack(side="left")

        # Status bar
        self._sb = tk.Label(self, text="Running checks…",
                            bg="#0a0a14", fg=DIM, font=("Consolas", 8), anchor="w")
        self._sb.pack(fill="x", side="bottom", padx=8, pady=2)

    def _make_section(self, title, items, pad):
        f = tk.LabelFrame(self, text=f" {title} ",
                          bg=BG, fg=DIM, font=("Consolas", 9), bd=1, relief="groove")
        f.pack(fill="x", **pad)
        for key, label in items:
            row = tk.Frame(f, bg=BG)
            row.pack(fill="x", padx=8, pady=2)
            icon = tk.Label(row, text="⏳", bg=BG, fg="#555588",
                            font=("Consolas", 11), width=3)
            icon.pack(side="left")
            tk.Label(row, text=f"{label:<50}", bg=BG, fg=FG,
                     font=("Consolas", 9)).pack(side="left")
            status_lbl = tk.Label(row, text="checking…", bg=BG, fg=DIM,
                                  font=("Consolas", 9))
            status_lbl.pack(side="left")
            self._status[key] = (icon, status_lbl)

    # ─────────────────────────────────────────────────────────────────────────
    #  Logging / status helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _log_msg(self, msg: str):
        def _do():
            self._log.config(state="normal")
            self._log.insert("end", msg)
            self._log.see("end")
            self._log.config(state="disabled")
        self.after(0, _do)

    def _set_item(self, key, icon, color, status_text):
        def _do():
            if key in self._status:
                self._status[key][0].config(text=icon, fg=color)
                self._status[key][1].config(text=status_text, fg=color)
        self.after(0, _do)

    def _set_sb(self, msg):
        self.after(0, lambda: self._sb.config(text=msg))

    def _copy_log(self):
        text = self._log.get("1.0", "end").strip()
        self.clipboard_clear()
        self.clipboard_append(text)
        self._set_sb("Log copied to clipboard")

    def _clear_log(self):
        self._log.config(state="normal")
        self._log.delete("1.0", "end")
        self._log.config(state="disabled")

    # ─────────────────────────────────────────────────────────────────────────
    #  Full check (runs in background thread)
    # ─────────────────────────────────────────────────────────────────────────
    def _run_all_checks(self):
        self._issues.clear()
        self._fix_btn.config(state="disabled")
        self._recheck_btn.config(state="disabled")
        self._log_msg("\n═══ System Check ═══\n")
        self._set_sb("Checking all dependencies…")
        threading.Thread(target=self._do_checks, daemon=True).start()

    def _do_checks(self):
        any_issue = False

        # ── 1. Python in PATH ──────────────────────────────────────────────
        if shutil.which("python"):
            self._set_item("python_path", "✅", GRN, "Python found in PATH")
            self._log_msg("✅ Python in PATH\n")
        else:
            self._set_item("python_path", "⚠️", ORG,
                           "Not in PATH (using direct path — OK for this launcher)")
            self._log_msg("⚠️  Python not in system PATH — launcher uses direct path, OK\n")

        # ── 2. ffmpeg ─────────────────────────────────────────────────────
        if _ffmpeg_in_path():
            self._set_item("ffmpeg", "✅", GRN, "ffmpeg found in PATH")
            self._log_msg("✅ ffmpeg in PATH\n")
        else:
            bin_dir = _ffmpeg_bin_dir()
            if bin_dir:
                ok, msg = _add_to_user_path(str(bin_dir))
                if ok:
                    self._set_item("ffmpeg", "✅", GRN,
                                   f"ffmpeg added to user PATH ({bin_dir.name})")
                    self._log_msg(f"✅ ffmpeg found in project, added to PATH: {bin_dir}\n")
                else:
                    self._set_item("ffmpeg", "⚠️", ORG, "Found but PATH update failed")
                    self._log_msg(f"⚠️  PATH update failed: {msg}\n")
                    cmd = (f'[System.Environment]::SetEnvironmentVariable("Path",'
                           f'[System.Environment]::GetEnvironmentVariable("Path","User")'
                           f'+";{bin_dir}","User")')
                    self._issues.append(
                        lambda c=cmd: show_powershell_popup(
                            self, "Add ffmpeg to PATH",
                            "ffmpeg found in project but could not be added to PATH. "
                            "Run this in PowerShell (no admin needed):", [c]))
                    any_issue = True
            else:
                self._set_item("ffmpeg", "❌", RED, "Not found — download required")
                self._log_msg("❌ ffmpeg not found\n")
                ffmpeg_target = str(FFMPEG_DIR / "bin")
                self._issues.append(
                    lambda: show_download_popup(
                        self, "ffmpeg.exe", ffmpeg_target, FFMPEG_URLS,
                        extra_note=(
                            "Download the zip, extract it, place ffmpeg.exe into:\n"
                            f"{ffmpeg_target}\n"
                            "Then click Re-check to add it to PATH automatically."
                        )))
                any_issue = True

        # ── 3. NVIDIA driver ──────────────────────────────────────────────
        nv_ok, nv_out = _nvidia_smi_ok()
        if nv_ok:
            ver_line = next((l for l in nv_out.splitlines() if "Driver Version" in l), "")
            self._set_item("nvidia_driver", "✅", GRN,
                           ver_line.strip() if ver_line else "NVIDIA driver present")
            self._log_msg("✅ NVIDIA driver present\n")
        else:
            self._set_item("nvidia_driver", "❌", RED,
                           "nvidia-smi not found — driver / GPU missing")
            self._log_msg("❌ nvidia-smi not found\n")
            self._issues.append(
                lambda: show_download_popup(
                    self, "NVIDIA GPU Driver + CUDA Toolkit", str(ROOT),
                    CUDA_URLS,
                    extra_note="Install the NVIDIA driver first, then CUDA Toolkit. Reboot after."))
            any_issue = True

        # ── 4. CUDA in onnxruntime ─────────────────────────────────────────
        cuda_ok = _onnx_cuda_available()
        if cuda_ok:
            self._set_item("cuda_runtime", "✅", GRN, "CUDAExecutionProvider available ✅")
            self._log_msg("✅ CUDA provider active in onnxruntime\n")
        elif not _pkg_ok("onnxruntime"):
            self._set_item("cuda_runtime", "⏳", DIM, "Waiting for onnxruntime install")
        elif nv_ok:
            self._set_item("cuda_runtime", "⚠️", ORG,
                           "NVIDIA driver OK but CUDA DLLs missing (see Fix All)")
            self._log_msg(
                "⚠️  onnxruntime-gpu installed but CUDA not available.\n"
                "    Likely cause: CUDA Toolkit DLLs missing (cublasLt64_12.dll etc.)\n"
                "    Fix: Install CUDA Toolkit 12.x from nvidia.com then reinstall onnxruntime-gpu\n"
            )
            cuda_cmd = (
                f"# ⚠️  Close ALL Python processes first (app.py, VS Code terminals, etc.)\n"
                f"#\n"
                f"# Step 1: Download and install CUDA Toolkit 12.x from:\n"
                f"#   https://developer.nvidia.com/cuda-downloads\n"
                f"# Step 2: Reboot your PC after CUDA installs\n"
                f"# Step 3: Open PowerShell and run:\n"
                f"py -{PY_VER} -m pip install --force-reinstall onnxruntime-gpu\n"
                f"\n"
                f"# If you get 'Access is denied' on a .dll:\n"
                f"py -{PY_VER} -m pip install --force-reinstall --user onnxruntime-gpu"
            )
            self._issues.append(
                lambda c=cuda_cmd: show_powershell_popup(
                    self, "CUDA DLLs Missing",
                    "onnxruntime-gpu is installed but CUDA Toolkit DLLs are missing "
                    "(e.g. cublasLt64_12.dll). Install CUDA Toolkit 12.x from "
                    "https://developer.nvidia.com/cuda-downloads, reboot, "
                    "then run the command below:",
                    [c]))
            any_issue = True
        else:
            self._set_item("cuda_runtime", "⚠️", ORG, "Cannot check — no NVIDIA driver")

        # ── 5. Python packages ────────────────────────────────────────────
        for imp, pip, _ in [
            ("PIL",          "Pillow",  ""),
            ("numpy",        "numpy",   ""),
        ]:
            if _pkg_ok(imp):
                self._set_item(pip, "✅", GRN, "installed")
                self._log_msg(f"✅ {pip}\n")
            else:
                self._set_item(pip, "❌", RED, "MISSING — will auto-install")
                self._log_msg(f"❌ {pip} missing\n")
                any_issue = True

        onnx_ok = _pkg_ok(ONNX_IMPORT)
        use_gpu  = self._use_gpu.get()
        if onnx_ok and (not use_gpu or cuda_ok):
            label = "installed" + (" + CUDA ✅" if cuda_ok else " (CPU only)")
            self._set_item("onnxruntime", "✅", GRN, label)
            self._log_msg(f"✅ onnxruntime ({label})\n")
        elif onnx_ok and use_gpu and not cuda_ok:
            self._set_item("onnxruntime", "⚠️", ORG,
                           "installed — CUDA unavailable (see GPU section above)")
        else:
            self._set_item("onnxruntime", "❌", RED, "MISSING — will auto-install")
            self._log_msg("❌ onnxruntime missing\n")
            any_issue = True

        # ── 6. AI model file ─────────────────────────────────────────────
        if MODEL_PATH.exists():
            size_mb = MODEL_PATH.stat().st_size / 1_048_576
            self._set_item("model_file", "✅", GRN, f"present ({size_mb:.1f} MB)")
            self._log_msg(f"✅ Model: {MODEL_PATH} ({size_mb:.1f} MB)\n")
        else:
            self._set_item("model_file", "❌", RED,
                           "Missing — will auto-download (~95 MB)")
            self._log_msg("❌ depth_anything_small.onnx not found\n")
            any_issue = True

        # ── 7. USE EDITION 2 — File & Path Access Check ───────────────────
        self._log_msg("\n─── USE EDITION 2 Path & Access Check ───\n")

        # 7a. Required files exist
        for key, label, path in [
            ("file_app",     "app.py",           UE2_FILES["app.py"]),
            ("file_process", "process_video.py",  UE2_FILES["process_video.py"]),
            ("file_viewer",  "viewer3d.html",      UE2_FILES["viewer3d.html"]),
        ]:
            if path.exists() and path.stat().st_size > 0:
                self._set_item(key, "✅", GRN, f"found ({path.stat().st_size:,} bytes)")
                self._log_msg(f"✅ {label} exists\n")
            else:
                self._set_item(key, "❌", RED, "MISSING — re-create from source")
                self._log_msg(f"❌ {label} missing at {path}\n")
                any_issue = True

        # 7b. Model readable from HERE
        if MODEL_PATH.exists():
            try:
                with open(MODEL_PATH, "rb") as f:
                    f.read(64)  # read first 64 bytes
                self._set_item("model_readable", "✅", GRN,
                               f"readable from USE EDITION 2/  (relative: {MODEL_PATH.relative_to(HERE.parent)})")
                self._log_msg(f"✅ Model readable from USE EDITION 2/\n")
            except Exception as e:
                self._set_item("model_readable", "❌", RED, f"Read error: {e}")
                self._log_msg(f"❌ Cannot read model: {e}\n")
                any_issue = True
        else:
            self._set_item("model_readable", "⏳", DIM,
                           "Skipped — model file missing (see above)")

        # 7c. Model actually loadable by onnxruntime (end-to-end test)
        if MODEL_PATH.exists() and _pkg_ok("onnxruntime"):
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                # Use CPU only for this test — fast, no CUDA required
                sess = ort.InferenceSession(str(MODEL_PATH), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
                inp = sess.get_inputs()[0]
                self._set_item("model_loadable", "✅", GRN,
                               f"session OK  input: {inp.name} {inp.shape}")
                self._log_msg(f"✅ ONNX model loads cleanly (input: {inp.name} {inp.shape})\n")
            except Exception as e:
                self._set_item("model_loadable", "❌", RED, f"Load error: {e}")
                self._log_msg(f"❌ Model load failed: {e}\n")
                any_issue = True
        else:
            self._set_item("model_loadable", "⏳", DIM,
                           "Skipped — model or onnxruntime missing")

        # 7d. output/ directory writable
        try:
            test_color = HERE / "output" / "color"
            test_depth = HERE / "output" / "depth"
            test_color.mkdir(parents=True, exist_ok=True)
            test_depth.mkdir(parents=True, exist_ok=True)
            # Write a temp file
            probe = test_color / "_write_test.tmp"
            probe.write_text("ok")
            probe.unlink()
            self._set_item("output_writable", "✅", GRN,
                           f"output/color/ and output/depth/ writable")
            self._log_msg("✅ output/ directories are writable\n")
        except Exception as e:
            self._set_item("output_writable", "❌", RED, f"Write error: {e}")
            self._log_msg(f"❌ Cannot write to output/: {e}\n")
            any_issue = True

        # 7e. ffmpeg actually callable as subprocess (same way process_video.py calls it)
        ffmpeg_cmd = _ffmpeg_path()
        if ffmpeg_cmd:
            try:
                r = subprocess.run([ffmpeg_cmd, "-version"],
                                   capture_output=True, text=True, timeout=8)
                if r.returncode == 0:
                    ver_line = r.stdout.splitlines()[0] if r.stdout else "ok"
                    self._set_item("ffmpeg_callable", "✅", GRN,
                                   f"subprocess OK  ({ver_line[:60]})")
                    self._log_msg(f"✅ ffmpeg callable: {ver_line[:80]}\n")
                else:
                    raise RuntimeError(r.stderr[:200])
            except Exception as e:
                self._set_item("ffmpeg_callable", "❌", RED, f"Subprocess error: {e}")
                self._log_msg(f"❌ ffmpeg subprocess failed: {e}\n")
                any_issue = True
        else:
            self._set_item("ffmpeg_callable", "❌", RED,
                           "ffmpeg not found — install it first (see above)")
            any_issue = True

        # 7f. All Python imports actually work (not just installed, but importable)
        import_errors = []
        for mod in ["numpy", "PIL", "onnxruntime"]:
            try:
                importlib.import_module(mod)
            except ImportError as e:
                import_errors.append(f"{mod}: {e}")
        if not import_errors:
            self._set_item("imports_ok", "✅", GRN,
                           "numpy ✅  PIL ✅  onnxruntime ✅")
            self._log_msg("✅ All Python imports successful\n")
        else:
            self._set_item("imports_ok", "❌", RED,
                           "Import error — " + "; ".join(import_errors))
            self._log_msg(f"❌ Import error(s): {import_errors}\n")
            any_issue = True

        # 7g. Port 8765 available
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", HTTP_PORT))
            s.close()
            self._set_item("port_free", "✅", GRN,
                           f"127.0.0.1:{HTTP_PORT} is free ✅")
            self._log_msg(f"✅ Port {HTTP_PORT} is available\n")
        except OSError:
            self._set_item("port_free", "⚠️", ORG,
                           f"Port {HTTP_PORT} in use — another server may already be running")
            self._log_msg(
                f"⚠️  Port {HTTP_PORT} is in use. If app.py is already running, "
                f"this is fine. Otherwise close whatever is using that port.\n")

        # ── Summary ─────────────────────────────────────────────────────────
        if any_issue:
            self._set_sb("⚠️  Issues found — click 'Fix All' to auto-resolve what's possible")
            self.after(0, lambda: self._fix_btn.config(state="normal"))
        else:
            self._set_sb("✅  All checks passed — USE EDITION 2 is ready to run!")
            self._log_msg("\n✅  All dependencies and paths verified — launch app.py to begin.\n")

        self.after(0, lambda: self._recheck_btn.config(state="normal"))

        if self._issues:
            self._log_msg(f"\n⚠️  {len(self._issues)} issue(s) require attention — "
                          f"opening dialogs now…\n")
            for fn in self._issues:
                self.after(300, fn)

    # ─────────────────────────────────────────────────────────────────────────
    #  Fix All
    # ─────────────────────────────────────────────────────────────────────────
    def _on_fix_all(self):
        self._fix_btn.config(state="disabled")
        self._recheck_btn.config(state="disabled")
        threading.Thread(target=self._do_fix_all, daemon=True).start()

    def _do_fix_all(self):
        self._log_msg("\n═══ Installing / Fixing ═══\n")
        use_gpu = self._use_gpu.get()

        # Upgrade pip quietly
        subprocess.run([PYTHON, "-m", "pip", "install", "--upgrade", "pip"],
                       capture_output=True)

        # Python packages
        for imp, pip, _ in [
            ("PIL",   "Pillow", ""),
            ("numpy", "numpy",  ""),
        ]:
            if not _pkg_ok(imp):
                self._log_msg(f"📦 Installing {pip}…\n")
                ok, out = _pip_install(pip)
                tail = out[-600:] if len(out) > 600 else out
                self._log_msg(tail)
                if ok:
                    self._set_item(pip, "✅", GRN, "installed")
                    self._log_msg(f"✅ {pip} installed\n")
                else:
                    self._set_item(pip, "❌", RED, "Install failed — see log")
                    self._log_msg(f"❌ {pip} failed\n")

        # onnxruntime
        if not _pkg_ok(ONNX_IMPORT):
            pkg = ONNX_GPU_PKG if use_gpu else ONNX_CPU_PKG
            self._log_msg(f"📦 Installing {pkg}…\n")
            ok, out = _pip_install(pkg)
            self._log_msg(out[-600:] if len(out) > 600 else out)
            if not ok and use_gpu:
                self._log_msg("⚠️  GPU install failed — falling back to CPU…\n")
                ok, out = _pip_install(ONNX_CPU_PKG)
                self._log_msg(out[-600:] if len(out) > 600 else out)
            if ok:
                self._set_item("onnxruntime", "✅", GRN,
                               "installed" + (" + CUDA" if _onnx_cuda_available() else " (CPU)"))
        elif use_gpu and not _onnx_cuda_available() and _nvidia_smi_ok()[0]:
            # Has NVIDIA but CUDA DLLs missing — show dialog rather than blindly reinstalling
            self._log_msg(
                "⚠️  onnxruntime-gpu installed but CUDA unavailable.\n"
                "    CUDA Toolkit DLLs are likely missing.\n"
                "    Please install CUDA Toolkit 12.x from:\n"
                "    https://developer.nvidia.com/cuda-downloads\n"
                "    Then reboot and click Re-check.\n"
            )

        # AI model download
        if not MODEL_PATH.exists():
            self._log_msg("⬇️  Downloading depth_anything_small.onnx (~95 MB)…\n")
            self.after(0, lambda: self._prog_frame.pack(fill="x", padx=12, pady=(0, 4)))
            downloaded = False
            for label, url in MODEL_URLS:
                self._log_msg(f"   Trying: {label}…\n")

                def _progress(pct):
                    self.after(0, lambda p=pct: (
                        self._model_progress_var.set(p),
                        self._prog_label.config(text=f"{p}%")))

                ok, msg = _download_file(url, MODEL_PATH, _progress)
                if ok:
                    size_mb = MODEL_PATH.stat().st_size / 1_048_576
                    self._set_item("model_file", "✅", GRN,
                                   f"downloaded ({size_mb:.1f} MB)")
                    self._log_msg(f"✅ Model downloaded ({size_mb:.1f} MB)\n")
                    downloaded = True
                    break
                else:
                    self._log_msg(f"   ❌ Failed: {msg}\n")

            if not downloaded:
                self._set_item("model_file", "❌", RED,
                               "Auto-download failed — see manual instructions")
                self._log_msg("❌ All download attempts failed\n")
                self.after(0, lambda: show_download_popup(
                    self, "depth_anything_small.onnx", str(ROOT), MODEL_URLS,
                    extra_note=(
                        "Download the file and rename it to 'depth_anything_small.onnx'.\n"
                        f"Place it in:  {ROOT}"
                    )
                ))
            self.after(0, lambda: self._prog_frame.pack_forget())

        # Create output directories proactively
        try:
            (HERE / "output" / "color").mkdir(parents=True, exist_ok=True)
            (HERE / "output" / "depth").mkdir(parents=True, exist_ok=True)
            self._log_msg("✅ output/color/ and output/depth/ directories ready\n")
        except Exception as e:
            self._log_msg(f"⚠️  Could not create output dirs: {e}\n")

        self._log_msg("\n═══ Done — re-running checks… ═══\n")
        self.after(0, self._run_all_checks)


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = InstallerApp()
    app.mainloop()
