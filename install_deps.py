#!/usr/bin/env python
"""
DISPLACE-MINECRAFT — Full Dependency Installer & System Health Checker
Checks PATH, FFmpeg, NVIDIA/CUDA, Python packages, and the AI model file.
Auto-installs what it can; provides admin PowerShell commands or manual
download instructions for everything else.
"""

import sys
import os
import subprocess
import threading
import importlib
import shutil
import ctypes
import platform
import urllib.request
import tkinter as tk
from tkinter import scrolledtext, ttk, messagebox
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────────────────────
PYTHON      = sys.executable
PY_VER      = f"{sys.version_info.major}.{sys.version_info.minor}"  # e.g. "3.12"
BASE_DIR    = Path(__file__).parent.resolve()
FFMPEG_DIR  = BASE_DIR / "ffmpeg_temp"
MODEL_PATH  = BASE_DIR / "depth_anything_small.onnx"

# Python packages: (import_name, pip_package, description)
PY_PACKAGES = [
    ("mss",           "mss",            "Ultra-fast screen capture"),
    ("PIL",           "Pillow",         "Image processing (resize, save)"),
    ("numpy",         "numpy",          "Numerical arrays"),
    ("imageio_ffmpeg","imageio-ffmpeg", "PNG frames → MP4 encoder"),
]

# ONNX Runtime handled separately (GPU vs CPU choice)
ONNX_IMPORT  = "onnxruntime"
ONNX_GPU_PKG = "onnxruntime-gpu"
ONNX_CPU_PKG = "onnxruntime"

# AI model download sources (tried in order)
# File is saved directly as depth_anything_small.onnx regardless of source filename.
MODEL_URLS = [
    ("GitHub fabio-sim/Depth-Anything-ONNX (primary)",
     "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits.onnx"),
    ("HuggingFace mirror",
     "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.onnx"),
]

# FFmpeg download sources
FFMPEG_URLS = [
    ("gyan.dev (Windows essentials build)",  "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"),
    ("BtbN GitHub Releases (auto-builds)",   "https://github.com/BtbN/FFmpeg-Builds/releases"),
    ("FFmpeg official download page",        "https://ffmpeg.org/download.html"),
]

# CUDA / NVIDIA download sources
CUDA_URLS = [
    ("NVIDIA CUDA Toolkit (latest)",         "https://developer.nvidia.com/cuda-downloads"),
    ("NVIDIA cuDNN (optional, for speed)",   "https://developer.nvidia.com/cudnn"),
    ("NVIDIA Driver Downloads",              "https://www.nvidia.com/en-us/geforce/drivers/"),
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
    """Returns (found: bool, output: str)."""
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=8)
        return r.returncode == 0, r.stdout.strip()
    except FileNotFoundError:
        return False, "nvidia-smi not found"
    except Exception as e:
        return False, str(e)


def _ffmpeg_in_path() -> bool:
    return shutil.which("ffmpeg") is not None


def _ffmpeg_in_project() -> Path | None:
    """Return path to ffmpeg.exe inside the project's ffmpeg_temp/ if it exists."""
    for p in [FFMPEG_DIR / "ffmpeg.exe",
              FFMPEG_DIR / "bin" / "ffmpeg.exe"]:
        if p.exists():
            return p.parent
    return None


def _add_to_user_path(directory: str) -> tuple:
    """
    Add directory to the current user's PATH via the registry (no admin needed).
    Returns (success: bool, message: str).
    """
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

        # Broadcast the change so new processes pick it up
        HWND_BROADCAST   = 0xFFFF
        WM_SETTINGCHANGE = 0x001A
        ctypes.windll.user32.SendMessageTimeoutW(
            HWND_BROADCAST, WM_SETTINGCHANGE, 0, "Environment",
            2, 5000, None)
        return True, f"Added to user PATH: {directory}"
    except Exception as e:
        return False, str(e)


def _pip_install(pkg: str) -> tuple:
    """Run pip install <pkg>. Returns (ok: bool, output: str)."""
    try:
        r = subprocess.run(
            [PYTHON, "-m", "pip", "install", "--upgrade", pkg],
            capture_output=True, text=True, timeout=300)
        return r.returncode == 0, r.stdout + r.stderr
    except Exception as e:
        return False, str(e)


def _download_file(url: str, dest: Path, progress_fn=None) -> tuple:
    """Download url → dest, calling progress_fn(pct) periodically."""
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
#  Popup dialogs
# ─────────────────────────────────────────────────────────────────────────────
BG   = "#1a1a2e"
BG2  = "#16213e"
BG3  = "#0f3460"
FG   = "#ddeeff"
RED  = "#e94560"
GRN  = "#2ecc71"
ORG  = "#f39c12"
DIM  = "#666688"


def _copy_to_clipboard(root, text: str):
    root.clipboard_clear()
    root.clipboard_append(text)


def show_powershell_popup(parent, title: str, description: str, commands: list):
    """
    Shows a modal dialog with PowerShell admin commands the user should run.
    commands = list of strings (one command per entry).
    """
    dlg = tk.Toplevel(parent)
    dlg.title(title)
    dlg.configure(bg=BG)
    dlg.grab_set()
    dlg.resizable(True, False)
    dlg.minsize(600, 300)

    tk.Label(dlg, text="⚠️  Admin Action Required", font=("Consolas", 13, "bold"),
             fg=ORG, bg=BG).pack(padx=16, pady=(14, 4))
    tk.Label(dlg, text=description, font=("Consolas", 9), fg=FG, bg=BG,
             wraplength=560, justify="left").pack(padx=16, pady=(0, 8))

    for i, cmd in enumerate(commands, 1):
        frame = tk.LabelFrame(dlg, text=f" Command {i} ", bg=BG, fg=DIM,
                              font=("Consolas", 8), bd=1, relief="groove")
        frame.pack(fill="x", padx=14, pady=4)
        txt = tk.Text(frame, bg="#0d0d1a", fg="#00ff88", font=("Consolas", 9),
                      height=max(2, cmd.count("\n") + 2), relief="flat", wrap="word")
        txt.insert("1.0", cmd)
        txt.config(state="disabled")
        txt.pack(fill="x", padx=6, pady=6)
        tk.Button(frame, text="📋  Copy", bg=BG3, fg=FG, relief="flat",
                  font=("Consolas", 9), cursor="hand2", padx=8, pady=3,
                  command=lambda c=cmd: _copy_to_clipboard(dlg, c)).pack(
                  anchor="e", padx=6, pady=(0, 6))

    tk.Label(dlg, text="Run the above in PowerShell as Administrator, then re-check.",
             font=("Consolas", 9, "italic"), fg=DIM, bg=BG).pack(padx=16, pady=(4, 4))

    tk.Button(dlg, text="OK — Got It", command=dlg.destroy,
              bg=RED, fg="white", relief="flat", font=("Consolas", 10, "bold"),
              padx=18, pady=7, cursor="hand2").pack(pady=(6, 14))


def show_download_popup(parent, filename: str, target_folder: str,
                        urls: list, extra_note: str = ""):
    """
    Shows a modal dialog telling the user to manually download a file.
    urls = list of (label, url) tuples.
    """
    import webbrowser
    dlg = tk.Toplevel(parent)
    dlg.title(f"Manual Download Required — {filename}")
    dlg.configure(bg=BG)
    dlg.grab_set()
    dlg.resizable(True, False)
    dlg.minsize(640, 320)

    tk.Label(dlg, text=f"📥  Manual Download Required",
             font=("Consolas", 13, "bold"), fg=RED, bg=BG).pack(padx=16, pady=(14, 4))
    tk.Label(dlg, text=f"File needed:  {filename}",
             font=("Consolas", 10, "bold"), fg=FG, bg=BG).pack(padx=16, anchor="w")
    tk.Label(dlg,
             text=f"Place in folder:  {target_folder}",
             font=("Consolas", 9), fg=ORG, bg=BG).pack(padx=16, anchor="w", pady=(2, 8))

    # Copyable folder path
    path_frame = tk.Frame(dlg, bg=BG)
    path_frame.pack(fill="x", padx=14, pady=(0, 8))
    path_entry = tk.Entry(path_frame, bg="#0d0d1a", fg="#00ff88",
                          font=("Consolas", 9), relief="flat", readonlybackground="#0d0d1a")
    path_entry.insert(0, target_folder)
    path_entry.config(state="readonly")
    path_entry.pack(side="left", fill="x", expand=True)
    tk.Button(path_frame, text="📋", bg=BG3, fg=FG, relief="flat",
              font=("Consolas", 9), cursor="hand2", padx=6,
              command=lambda: _copy_to_clipboard(dlg, target_folder)).pack(side="left", padx=4)

    tk.Label(dlg, text="Recommended download sources:",
             font=("Consolas", 9, "bold"), fg=DIM, bg=BG).pack(padx=16, anchor="w")

    for label, url in urls:
        row = tk.Frame(dlg, bg=BG)
        row.pack(fill="x", padx=14, pady=2)
        tk.Label(row, text=f"• {label}:", font=("Consolas", 9), fg=FG, bg=BG,
                 width=34, anchor="w").pack(side="left")
        link = tk.Label(row, text=url, font=("Consolas", 9), fg="#5588ff", bg=BG,
                        cursor="hand2")
        link.pack(side="left")
        link.bind("<Button-1>", lambda e, u=url: webbrowser.open(u))
        tk.Button(row, text="Open", bg=BG3, fg=FG, relief="flat",
                  font=("Consolas", 8), cursor="hand2", padx=5,
                  command=lambda u=url: webbrowser.open(u)).pack(side="left", padx=4)

    if extra_note:
        tk.Label(dlg, text=extra_note, font=("Consolas", 9, "italic"),
                 fg=DIM, bg=BG, wraplength=580, justify="left").pack(
                 padx=16, pady=(8, 2))

    tk.Button(dlg, text="OK", command=dlg.destroy,
              bg=BG3, fg=FG, relief="flat", font=("Consolas", 10, "bold"),
              padx=18, pady=7, cursor="hand2").pack(pady=(10, 14))


# ─────────────────────────────────────────────────────────────────────────────
#  Main Installer Window
# ─────────────────────────────────────────────────────────────────────────────
class InstallerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DISPLACE — System Dependency Installer")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(700, 720)

        self._use_gpu   = tk.BooleanVar(value=True)
        self._status    = {}   # key → (icon_label, status_label)
        self._issues    = []   # list of callables that open fix dialogs
        self._model_progress_var = tk.DoubleVar(value=0)

        self._build_ui()
        self.after(300, self._run_all_checks)

    # ── UI ───────────────────────────────────────────────────────────
    def _build_ui(self):
        PAD = dict(padx=12, pady=5)

        # Title
        tf = tk.Frame(self, bg=BG2)
        tf.pack(fill="x")
        tk.Label(tf, text="⬛  DISPLACE — Full System Check & Installer",
                 font=("Consolas", 15, "bold"), fg=RED, bg=BG2).pack(
                 side="left", padx=16, pady=10)

        # Device selector
        dev = tk.LabelFrame(self, text=" Inference Device (for onnxruntime) ",
                             bg=BG, fg=DIM, font=("Consolas", 9), bd=1, relief="groove")
        dev.pack(fill="x", **PAD)
        tk.Radiobutton(dev, text="🖥  GPU (onnxruntime-gpu + CUDA — RTX 4070, recommended)",
                       variable=self._use_gpu, value=True,
                       bg=BG, fg=FG, selectcolor=BG3, activebackground=BG,
                       font=("Consolas", 10), cursor="hand2").pack(
                       anchor="w", padx=12, pady=(8, 2))
        tk.Radiobutton(dev, text="💻  CPU (onnxruntime — slower, no CUDA required)",
                       variable=self._use_gpu, value=False,
                       bg=BG, fg=FG, selectcolor=BG3, activebackground=BG,
                       font=("Consolas", 10), cursor="hand2").pack(
                       anchor="w", padx=12, pady=(2, 8))

        # ── Status sections ───────────────────────────────────────────
        self._make_section("System & PATH",        "sys",
            ["ffmpeg", "python_path"], PAD)
        self._make_section("GPU & CUDA",           "gpu",
            ["nvidia_driver", "cuda_runtime"], PAD)
        self._make_section("Python Packages",      "pkg",
            ["mss", "Pillow", "numpy", "imageio-ffmpeg", "onnxruntime"], PAD)
        self._make_section("AI Model File",        "model",
            ["depth_anything_small.onnx"], PAD)

        # Model progress bar (hidden until download starts)
        self._prog_frame = tk.Frame(self, bg=BG)
        self._prog_frame.pack(fill="x", padx=12, pady=(0, 4))
        tk.Label(self._prog_frame, text="Model download:",
                 bg=BG, fg=DIM, font=("Consolas", 9)).pack(side="left", padx=(0, 6))
        self._prog_bar = ttk.Progressbar(self._prog_frame, variable=self._model_progress_var,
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
            lf, bg="#0d0d1a", fg="#00ff88", font=("Consolas", 9),
            relief="flat", state="disabled", wrap="word", height=9)
        self._log.pack(fill="both", expand=True, padx=6, pady=(6, 2))

        log_btn_row = tk.Frame(lf, bg=BG)
        log_btn_row.pack(fill="x", padx=6, pady=(0, 6))
        tk.Button(log_btn_row, text="📋  Copy Log", command=self._copy_log,
                  bg=BG3, fg=FG, relief="flat", font=("Consolas", 9),
                  padx=10, pady=4, cursor="hand2").pack(side="left", padx=(0, 6))
        tk.Button(log_btn_row, text="🗑  Clear Log", command=self._clear_log,
                  bg=BG2, fg=DIM, relief="flat", font=("Consolas", 9),
                  padx=10, pady=4, cursor="hand2").pack(side="left")

        # Status bar
        self._sb = tk.Label(self, text="Running checks…",
                            bg="#0f0f1e", fg=DIM, font=("Consolas", 8), anchor="w")
        self._sb.pack(fill="x", side="bottom", padx=8, pady=2)

    def _make_section(self, title, prefix, keys, pad):
        f = tk.LabelFrame(self, text=f" {title} ",
                          bg=BG, fg=DIM, font=("Consolas", 9), bd=1, relief="groove")
        f.pack(fill="x", **pad)
        for key in keys:
            row = tk.Frame(f, bg=BG)
            row.pack(fill="x", padx=8, pady=2)
            icon = tk.Label(row, text="⏳", bg=BG, fg="#888888",
                            font=("Consolas", 11), width=3)
            icon.pack(side="left")
            name_lbl = tk.Label(row, text=f"{key:<30}", bg=BG, fg=FG,
                                font=("Consolas", 9))
            name_lbl.pack(side="left")
            status_lbl = tk.Label(row, text="checking…", bg=BG, fg=DIM,
                                  font=("Consolas", 9))
            status_lbl.pack(side="left")
            self._status[key] = (icon, status_lbl)

    # ── Logging ──────────────────────────────────────────────────────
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

    # ── Full check ───────────────────────────────────────────────────
    def _run_all_checks(self):
        self._issues.clear()
        self._fix_btn.config(state="disabled")
        self._recheck_btn.config(state="disabled")
        self._log_msg("\n═══ System Check ═══\n")
        self._set_sb("Checking all dependencies…")
        threading.Thread(target=self._do_checks, daemon=True).start()

    def _do_checks(self):
        any_issue = False

        # ── 1. Python in PATH ───────────────────────────────────
        py_in_path = shutil.which("python") is not None
        if py_in_path:
            self._set_item("python_path", "✅", GRN, "Python found in PATH")
            self._log_msg("✅ Python in PATH\n")
        else:
            self._set_item("python_path", "⚠️", ORG,
                           "Python not in system PATH (using direct path)")
            self._log_msg("⚠️  Python not in system PATH — launcher uses direct path, OK\n")

        # ── 2. FFmpeg ────────────────────────────────────────────
        if _ffmpeg_in_path():
            self._set_item("ffmpeg", "✅", GRN, "ffmpeg in PATH")
            self._log_msg("✅ FFmpeg in PATH\n")
        else:
            proj_dir = _ffmpeg_in_project()
            if proj_dir:
                ok, msg = _add_to_user_path(str(proj_dir))
                if ok:
                    self._set_item("ffmpeg", "✅", GRN,
                                   f"ffmpeg added to user PATH ({proj_dir})")
                    self._log_msg(f"✅ FFmpeg found in project, added to PATH: {proj_dir}\n")
                else:
                    self._set_item("ffmpeg", "⚠️", ORG,
                                   f"Found in project but PATH add failed — see log")
                    self._log_msg(f"⚠️  PATH add failed ({msg}) — will show PowerShell dialog\n")
                    cmd = (f'[System.Environment]::SetEnvironmentVariable('
                           f'"Path", [System.Environment]::GetEnvironmentVariable("Path","User") '
                           f'+ ";{proj_dir}", "User")')
                    self._issues.append(
                        lambda c=cmd, d=str(proj_dir): show_powershell_popup(
                            self, "Add FFmpeg to PATH",
                            "FFmpeg was found in the project folder but could not be added to PATH automatically. "
                            "Run this command in PowerShell (no admin needed) to fix it:",
                            [c]))
                    any_issue = True
            else:
                self._set_item("ffmpeg", "❌", RED, "Not found — download required")
                self._log_msg("❌ FFmpeg not found — manual download required\n")
                ffmpeg_target = str(FFMPEG_DIR / "bin")
                self._issues.append(
                    lambda: show_download_popup(
                        self, "ffmpeg.exe", ffmpeg_target, FFMPEG_URLS,
                        extra_note=(
                            "After downloading the zip, extract it and place the 'bin' folder "
                            f"contents (ffmpeg.exe, ffplay.exe, ffprobe.exe) into:\n{ffmpeg_target}\n"
                            "Then re-run this installer to add the folder to PATH automatically."
                        )))
                any_issue = True

        # ── 3. NVIDIA Drivers ────────────────────────────────────
        nv_ok, nv_out = _nvidia_smi_ok()
        if nv_ok:
            # Extract driver version from nvidia-smi output
            version_line = next((l for l in nv_out.splitlines() if "Driver Version" in l), "")
            self._set_item("nvidia_driver", "✅", GRN,
                           version_line.strip() if version_line else "NVIDIA driver present")
            self._log_msg(f"✅ NVIDIA driver present\n")
        else:
            self._set_item("nvidia_driver", "❌", RED,
                           "nvidia-smi not found — driver or GPU missing")
            self._log_msg("❌ nvidia-smi not found — NVIDIA driver may not be installed\n")
            self._issues.append(
                lambda: show_download_popup(
                    self, "NVIDIA GPU Driver", str(BASE_DIR),
                    CUDA_URLS,
                    extra_note=(
                        "Install the NVIDIA GeForce driver first, then the CUDA Toolkit. "
                        "Reboot after installation. GPU inference will not work without these."
                    )))
            any_issue = True

        # ── 4. CUDA runtime ─────────────────────────────────────
        cuda_ok = _onnx_cuda_available()
        if cuda_ok:
            self._set_item("cuda_runtime", "✅", GRN, "CUDAExecutionProvider available")
            self._log_msg("✅ CUDA execution provider active in onnxruntime\n")
        elif not _pkg_ok("onnxruntime"):
            self._set_item("cuda_runtime", "⏳", DIM, "Waiting for onnxruntime install")
        elif nv_ok:
            self._set_item("cuda_runtime", "⚠️", ORG,
                           "NVIDIA driver found but CUDA not in onnxruntime providers")
            self._log_msg("⚠️  NVIDIA driver present but onnxruntime-gpu reports no CUDA — "
                          "CUDA Toolkit may be missing\n")
            cuda_cmd = (
                f"# ⚠️  BEFORE running: close ALL Python windows (launcher, installer, VS Code terminals)\n"
                f"#\n"
                f"# 1. Download & install CUDA Toolkit from:\n"
                f"#    https://developer.nvidia.com/cuda-downloads\n"
                f"# 2. Reboot your PC after CUDA installs\n"
                f"# 3. Then run this command (targets Python {PY_VER} — same as this installer):\n"
                f"py -{PY_VER} -m pip install --force-reinstall onnxruntime-gpu\n"
                f"\n"
                f"# If you get 'Access is denied' on a .dll file, use --user flag instead:\n"
                f"py -{PY_VER} -m pip install --force-reinstall --user onnxruntime-gpu"
            )
            self._issues.append(
                lambda c=cuda_cmd: show_powershell_popup(
                    self, "CUDA Not Detected",
                    "onnxruntime-gpu is installed but CUDA is not available. "
                    "Install CUDA Toolkit from https://developer.nvidia.com/cuda-downloads "
                    "then run the command below to reinstall onnxruntime-gpu:",
                    [c]))
            any_issue = True
        else:
            self._set_item("cuda_runtime", "⚠️", ORG,
                           "Cannot check — no NVIDIA driver found")

        # ── 5. Python packages ───────────────────────────────────
        for imp, pip, desc in PY_PACKAGES:
            ok = _pkg_ok(imp)
            if ok:
                self._set_item(pip, "✅", GRN, f"installed")
                self._log_msg(f"✅ {pip}\n")
            else:
                self._set_item(pip, "❌", RED, f"MISSING — will auto-install")
                self._log_msg(f"❌ {pip} missing\n")
                any_issue = True

        # ONNX runtime
        onnx_ok = _pkg_ok(ONNX_IMPORT)
        cuda_in_onnx = _onnx_cuda_available() if onnx_ok else False
        use_gpu = self._use_gpu.get()
        if onnx_ok and (not use_gpu or cuda_in_onnx):
            label = "installed" + (" + CUDA ✅" if cuda_in_onnx else " (CPU only)")
            self._set_item("onnxruntime", "✅", GRN, label)
            self._log_msg(f"✅ onnxruntime ({label})\n")
        elif onnx_ok and use_gpu and not cuda_in_onnx:
            self._set_item("onnxruntime", "⚠️", ORG,
                           "installed but CUDA unavailable (see GPU section)")
        else:
            self._set_item("onnxruntime", "❌", RED, "MISSING — will auto-install")
            self._log_msg("❌ onnxruntime missing\n")
            any_issue = True

        # ── 6. AI Model file ─────────────────────────────────────
        if MODEL_PATH.exists():
            size_mb = MODEL_PATH.stat().st_size / 1_048_576
            self._set_item("depth_anything_small.onnx", "✅", GRN,
                           f"present ({size_mb:.1f} MB)")
            self._log_msg(f"✅ Model file: {MODEL_PATH} ({size_mb:.1f} MB)\n")
        else:
            self._set_item("depth_anything_small.onnx", "❌", RED,
                           "Missing — will attempt auto-download (~95 MB)")
            self._log_msg("❌ depth_anything_small.onnx not found — auto-download queued\n")
            any_issue = True

        # ── Summary ──────────────────────────────────────────────
        if any_issue:
            self._set_sb("⚠️  Issues found — click 'Fix All' to auto-resolve what's possible")
            self.after(0, lambda: self._fix_btn.config(state="normal"))
        else:
            self._set_sb("✅  All systems go — DISPLACE is ready!")
            self._log_msg("\n✅  All dependencies satisfied.\n")

        self.after(0, lambda: self._recheck_btn.config(state="normal"))

        # Auto-open ALL issue dialogs immediately if there are blocking issues
        if self._issues:
            self._log_msg(f"\n⚠️  {len(self._issues)} issue(s) require your attention — "
                          f"opening dialogs now…\n")
            for fn in self._issues:
                self.after(200, fn)

    # ── Fix All ──────────────────────────────────────────────────────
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
        for imp, pip, desc in PY_PACKAGES:
            if not _pkg_ok(imp):
                self._log_msg(f"📦 Installing {pip}…\n")
                ok, out = _pip_install(pip)
                self._log_msg(out[-800:] if len(out) > 800 else out)
                if ok:
                    self._set_item(pip, "✅", GRN, "installed")
                    self._log_msg(f"✅ {pip} installed\n")
                else:
                    self._set_item(pip, "❌", RED, "Install failed — see log")
                    self._log_msg(f"❌ {pip} failed\n")

        # ONNX runtime
        if not _pkg_ok(ONNX_IMPORT):
            pkg = ONNX_GPU_PKG if use_gpu else ONNX_CPU_PKG
            self._log_msg(f"📦 Installing {pkg}…\n")
            ok, out = _pip_install(pkg)
            self._log_msg(out[-800:] if len(out) > 800 else out)
            if not ok and use_gpu:
                self._log_msg("⚠️  GPU install failed — falling back to CPU…\n")
                ok, out = _pip_install(ONNX_CPU_PKG)
                self._log_msg(out[-800:] if len(out) > 800 else out)
            if ok:
                self._set_item("onnxruntime", "✅", GRN,
                               "installed" + (" + CUDA" if _onnx_cuda_available() else " (CPU)"))
        elif use_gpu and not _onnx_cuda_available() and _nvidia_smi_ok()[0]:
            # Reinstall GPU version
            self._log_msg("🔄 Reinstalling onnxruntime-gpu…\n")
            ok, out = _pip_install(f"--force-reinstall {ONNX_GPU_PKG}")
            self._log_msg(out[-400:] if len(out) > 400 else out)

        # AI Model file download
        if not MODEL_PATH.exists():
            self._log_msg(f"⬇️  Downloading depth_anything_small.onnx (~95 MB)…\n")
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
                    self._set_item("depth_anything_small.onnx", "✅", GRN,
                                   f"downloaded ({size_mb:.1f} MB)")
                    self._log_msg(f"✅ Model downloaded: {MODEL_PATH} ({size_mb:.1f} MB)\n")
                    downloaded = True
                    break
                else:
                    self._log_msg(f"   ❌ Failed: {msg}\n")

            if not downloaded:
                self._set_item("depth_anything_small.onnx", "❌", RED,
                               "Auto-download failed — showing manual instructions")
                self._log_msg("❌ All download attempts failed — opening manual download dialog\n")
                self.after(0, lambda: show_download_popup(
                    self,
                    "depth_anything_small.onnx",
                    str(BASE_DIR),
                    MODEL_URLS,
                    extra_note=(
                        "Download the file and rename it to 'depth_anything_small.onnx'. "
                        f"Place it directly in:\n{BASE_DIR}"
                    )
                ))

            self.after(0, lambda: self._prog_frame.pack_forget())

        self._log_msg("\n═══ Done ═══\n")
        self.after(0, self._run_all_checks)


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = InstallerApp()
    app.mainloop()
