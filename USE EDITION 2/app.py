#!/usr/bin/env python
"""
DISPLACE — USE EDITION 2  |  Pipeline Launcher  (CPU-only)
===========================================================
Double-click this file (or run: python app.py) to open the launcher.

Workflow:
  1. Delete previous frames with the red button (or dismiss the startup reminder)
  2. Pick your .mp4 file with Browse
  3. Choose how many CPU cores to use
  4. Click Generate 3D Video
  5. When done, click Open Viewer to launch viewer_app.py
"""

import os
import queue
import shutil
import subprocess
import sys
import time
import tkinter as tk
import tkinter.filedialog as filedialog
import tkinter.messagebox as messagebox
import tkinter.ttk as ttk
from pathlib import Path

# ── Import pipeline logic ──────────────────────────────────────────────────────
from pipeline import (
    PipelineWorker, find_ffmpeg,
    HERE, ONNX_MODEL, OUTPUT_DIR, COLOR_DIR, DEPTH_DIR, TARGET_FPS,
)

# ── Color palette ─────────────────────────────────────────────────────────────
BG        = "#0d0d1a"
BG2       = "#13132a"
PANEL     = "#1a1a36"
BORDER    = "#2a2a55"
ACCENT    = "#3a7bd5"      # blue — CPU theme
ACCENT2   = "#5599ff"
DANGER    = "#c0392b"      # red — delete button
DANGER2   = "#e74c3c"
TEXT      = "#d0d0ee"
MUTED     = "#6666aa"
FONT_MONO = ("Consolas", 10)
FONT_SMALL= ("Consolas", 9)

_VIEWER_SCRIPT  = HERE / "viewer_app.py"


# ═══════════════════════════════════════════════════════════════════════════════
#  Main GUI Application
# ═══════════════════════════════════════════════════════════════════════════════
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DISPLACE — 3D Video Pipeline  [CPU]")
        self.configure(bg=BG)
        self.resizable(False, False)

        self._worker: PipelineWorker | None = None
        self._msg_queue: queue.Queue = queue.Queue()
        self._running = False

        self._build_ui()
        self._run_prereq_check()
        self.after(100, self._poll_queue)

        # Center window on screen
        self.update_idletasks()
        w, h = self.winfo_width(), self.winfo_height()
        x = (self.winfo_screenwidth()  - w) // 2
        y = (self.winfo_screenheight() - h) // 2
        self.geometry(f"+{x}+{y}")

        # Show startup reminder after window is visible
        self.after(200, self._startup_reminder)

    # ── Build all widgets ─────────────────────────────────────────────────────
    def _build_ui(self):
        avail_cores = os.cpu_count() or 1

        # ── Header ──
        tk.Label(self, text="⬛  DISPLACE", font=("Consolas", 18, "bold"),
                 fg=ACCENT, bg=BG, pady=14).pack(fill="x")
        tk.Label(self, text="3D VIDEO DEPTH PIPELINE  —  USE EDITION 2  [CPU]",
                 font=FONT_SMALL, fg=MUTED, bg=BG).pack()

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=16, pady=(10, 0))

        # ── File picker ──
        fp = tk.Frame(self, bg=BG2, padx=16, pady=12)
        fp.pack(fill="x", padx=16, pady=(10, 0))

        tk.Label(fp, text="INPUT VIDEO", font=("Consolas", 8, "bold"),
                 fg=MUTED, bg=BG2).pack(anchor="w")

        row = tk.Frame(fp, bg=BG2)
        row.pack(fill="x", pady=(4, 0))

        self._path_var = tk.StringVar(value="No file selected")
        tk.Label(row, textvariable=self._path_var,
                 font=FONT_MONO, fg=TEXT, bg=PANEL,
                 anchor="w", padx=8, pady=6,
                 relief="flat", width=46,
                 wraplength=370).pack(side="left", fill="x", expand=True)
        tk.Button(row, text="Browse…", font=FONT_MONO,
                  fg=TEXT, bg=PANEL, activebackground=BORDER,
                  relief="flat", bd=0, padx=12, pady=6,
                  cursor="hand2",
                  command=self._browse).pack(side="left", padx=(6, 0))

        # ── Options row ──
        opt = tk.Frame(self, bg=BG, padx=16, pady=6)
        opt.pack(fill="x")

        self._skip_extract_var = tk.BooleanVar(value=False)
        self._skip_depth_var   = tk.BooleanVar(value=False)
        self._num_workers_var  = tk.IntVar(value=min(16, avail_cores))

        def chk(text, var):
            tk.Checkbutton(opt, text=text, variable=var,
                           font=FONT_SMALL, fg=MUTED, bg=BG,
                           selectcolor=PANEL, activebackground=BG,
                           activeforeground=TEXT,
                           relief="flat", bd=0, cursor="hand2").pack(side="left", padx=(0, 14))

        chk("Skip frame extraction", self._skip_extract_var)
        chk("Skip depth generation", self._skip_depth_var)

        # CPU core selector
        tk.Frame(opt, bg=BORDER, width=1).pack(side="left", fill="y", padx=(4, 10))
        tk.Label(opt, text="🖥 CPU cores:", font=FONT_SMALL,
                 fg=ACCENT, bg=BG).pack(side="left")
        tk.Spinbox(opt, from_=1, to=avail_cores,
                   textvariable=self._num_workers_var,
                   width=4, font=("Consolas", 10, "bold"),
                   bg=PANEL, fg=ACCENT,
                   buttonbackground=BORDER,
                   relief="flat", bd=1, cursor="hand2").pack(side="left", padx=(4, 0))
        tk.Label(opt, text=f"/ {avail_cores}",
                 font=FONT_SMALL, fg=MUTED, bg=BG).pack(side="left", padx=(4, 0))

        # ── Progress area ──
        pg = tk.Frame(self, bg=BG2, padx=16, pady=12)
        pg.pack(fill="x", padx=16, pady=(4, 0))

        top = tk.Frame(pg, bg=BG2)
        top.pack(fill="x")
        tk.Label(top, text="PROGRESS", font=("Consolas", 8, "bold"),
                 fg=MUTED, bg=BG2).pack(side="left")
        self._frame_lbl = tk.Label(top, text="Frame 0 / 0",
                                   font=("Consolas", 10, "bold"),
                                   fg=ACCENT, bg=BG2)
        self._frame_lbl.pack(side="right")

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("CPU.Horizontal.TProgressbar",
                        troughcolor=PANEL, background=ACCENT,
                        darkcolor=ACCENT, lightcolor=ACCENT2,
                        bordercolor=BG2, thickness=10)
        self._progress = ttk.Progressbar(pg,
                                         style="CPU.Horizontal.TProgressbar",
                                         orient="horizontal",
                                         length=440, mode="determinate")
        self._progress.pack(fill="x", pady=(6, 4))

        self._eta_lbl = tk.Label(pg, text="Waiting…",
                                 font=FONT_SMALL, fg=MUTED, bg=BG2)
        self._eta_lbl.pack(anchor="w")

        # ── Log box ──
        log_outer = tk.Frame(self, bg=BG, padx=16, pady=4)
        log_outer.pack(fill="x")
        tk.Label(log_outer, text="LOG", font=("Consolas", 8, "bold"),
                 fg=MUTED, bg=BG).pack(anchor="w")

        log_inner = tk.Frame(log_outer, bg=PANEL, padx=4, pady=4)
        log_inner.pack(fill="x")
        self._log = tk.Text(log_inner, height=9, width=64,
                            font=FONT_SMALL, bg=PANEL, fg=TEXT,
                            insertbackground=ACCENT, relief="flat",
                            state="disabled", wrap="word",
                            selectbackground=BORDER)
        scr = tk.Scrollbar(log_inner, command=self._log.yview,
                           bg=PANEL, troughcolor=BG, relief="flat")
        self._log.config(yscrollcommand=scr.set)
        self._log.pack(side="left", fill="both", expand=True)
        scr.pack(side="right", fill="y")

        # ── Buttons ──
        btn = tk.Frame(self, bg=BG, padx=16, pady=12)
        btn.pack(fill="x")

        # Row 1: Generate + Stop
        row1 = tk.Frame(btn, bg=BG)
        row1.pack(fill="x", pady=(0, 6))

        self._start_btn = tk.Button(row1,
                                    text="▶  Generate 3D Video",
                                    font=("Consolas", 11, "bold"),
                                    fg="white", bg=ACCENT,
                                    activebackground="#2a5ba5",
                                    activeforeground="white",
                                    relief="flat", bd=0,
                                    padx=18, pady=9,
                                    cursor="hand2",
                                    command=self._start)
        self._start_btn.pack(side="left")

        self._stop_btn = tk.Button(row1, text="■  Stop",
                                   font=FONT_MONO,
                                   fg=TEXT, bg=PANEL,
                                   activebackground=BORDER,
                                   relief="flat", bd=0,
                                   padx=12, pady=9,
                                   cursor="hand2",
                                   state="disabled",
                                   command=self._stop)
        self._stop_btn.pack(side="left", padx=(8, 0))

        # Row 2: Delete + Open Viewer
        row2 = tk.Frame(btn, bg=BG)
        row2.pack(fill="x")

        self._delete_btn = tk.Button(row2,
                                     text="🗑  Delete All Frames",
                                     font=FONT_MONO,
                                     fg="white", bg=DANGER,
                                     activebackground=DANGER2,
                                     activeforeground="white",
                                     relief="flat", bd=0,
                                     padx=12, pady=7,
                                     cursor="hand2",
                                     command=self._delete_frames)
        self._delete_btn.pack(side="left")

        self._viewer_btn = tk.Button(row2,
                                     text="🖥  Open Viewer",
                                     font=FONT_MONO,
                                     fg=TEXT, bg=PANEL,
                                     activebackground=BORDER,
                                     relief="flat", bd=0,
                                     padx=12, pady=7,
                                     cursor="hand2",
                                     command=self._open_viewer)
        self._viewer_btn.pack(side="right")

        # ── Status bar ──
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", side="bottom")
        self._status_var = tk.StringVar(value="Ready — select an MP4 file to begin")
        tk.Label(self, textvariable=self._status_var,
                 font=FONT_SMALL, fg=MUTED, bg=BG,
                 anchor="w", pady=4, padx=16).pack(fill="x", side="bottom")

    # ── Startup reminder popup ────────────────────────────────────────────────
    def _startup_reminder(self):
        color_count = len(list(COLOR_DIR.glob("color_*.jpg"))) if COLOR_DIR.exists() else 0
        depth_count = len(list(DEPTH_DIR.glob("depth_*.png"))) if DEPTH_DIR.exists() else 0

        if color_count == 0 and depth_count == 0:
            return  # No old frames — nothing to warn about

        answer = messagebox.askokcancel(
            "⚠ Previous Frames Found",
            f"Found existing output files:\n"
            f"  • {color_count} color frames\n"
            f"  • {depth_count} depth frames\n\n"
            f"Before importing a new video, delete these to avoid\n"
            f"mixing sessions.\n\n"
            f"Click OK to DELETE them now, or Cancel to keep them.",
            icon="warning",
            parent=self,
        )
        if answer:
            self._do_delete_frames()

    # ── Prerequisites check ───────────────────────────────────────────────────
    def _run_prereq_check(self):
        issues = []
        if find_ffmpeg() is None:
            issues.append("⚠ ffmpeg not found — frame extraction will fail")
        if not ONNX_MODEL.exists():
            issues.append(f"⚠ depth_anything_small.onnx not found at {ONNX_MODEL}")
        if not _VIEWER_SCRIPT.exists():
            issues.append("⚠ viewer_app.py not found — Open Viewer will fail")
        for msg in issues:
            self._log_msg(msg)
        if not issues:
            cores = os.cpu_count() or "?"
            self._log_msg(f"System check passed ✓  ({cores} CPU cores available)")

    # ── File browser ──────────────────────────────────────────────────────────
    def _browse(self):
        path = filedialog.askopenfilename(
            title="Select MP4 video",
            filetypes=[("MP4 Video", "*.mp4"),
                       ("All video files", "*.mp4 *.mov *.avi *.mkv"),
                       ("All files", "*.*")]
        )
        if path:
            self._path_var.set(path)
            self._status_var.set(f"Selected: {Path(path).name}")

    # ── Delete all frames ─────────────────────────────────────────────────────
    def _delete_frames(self):
        color_count = len(list(COLOR_DIR.glob("color_*.jpg"))) if COLOR_DIR.exists() else 0
        depth_count = len(list(DEPTH_DIR.glob("depth_*.png"))) if DEPTH_DIR.exists() else 0

        if color_count == 0 and depth_count == 0:
            messagebox.showinfo("Nothing to Delete",
                                "No color or depth frames found in the output folder.",
                                parent=self)
            return

        confirmed = messagebox.askyesno(
            "Confirm Delete",
            f"This will permanently delete:\n"
            f"  • {color_count} color frames\n"
            f"  • {depth_count} depth frames\n\n"
            f"Are you sure?",
            icon="warning",
            parent=self,
        )
        if confirmed:
            self._do_delete_frames()

    def _do_delete_frames(self):
        deleted = 0
        errors  = []
        for d in [COLOR_DIR, DEPTH_DIR]:
            if d.exists():
                try:
                    shutil.rmtree(d)
                    deleted += 1
                    self._log_msg(f"Deleted: {d.name}/")
                except Exception as e:
                    errors.append(str(e))
                    self._log_msg(f"⚠ Could not delete {d.name}: {e}")
        if errors:
            self._status_var.set(f"Delete partially failed — see log")
        else:
            self._status_var.set(f"Deleted color + depth folders ✓")

    # ── Start pipeline ────────────────────────────────────────────────────────
    def _start(self):
        path_str  = self._path_var.get()
        skip_ex   = self._skip_extract_var.get()
        skip_dep  = self._skip_depth_var.get()
        n_workers = self._num_workers_var.get()

        if not skip_ex and (not path_str or path_str == "No file selected"):
            self._status_var.set("⚠ Please select an MP4 file first")
            return

        video = Path(path_str) if path_str and path_str != "No file selected" else None
        if video and not video.exists() and not skip_ex:
            self._status_var.set(f"⚠ File not found: {video.name}")
            return

        # Reset UI
        self._log.config(state="normal")
        self._log.delete("1.0", "end")
        self._log.config(state="disabled")
        self._progress["value"] = 0
        self._frame_lbl.config(text="Frame 0 / 0")
        self._eta_lbl.config(text="Starting…")
        self._running = True
        self._start_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        self._delete_btn.config(state="disabled")
        self._status_var.set(f"Pipeline running  [CPU ×{n_workers}]…")

        self._msg_queue = queue.Queue()
        self._worker = PipelineWorker(
            video_path=video,
            msg_queue=self._msg_queue,
            skip_extraction=skip_ex,
            skip_depth=skip_dep,
            num_workers=n_workers,
        )
        self._worker.start()

    # ── Stop ──────────────────────────────────────────────────────────────────
    def _stop(self):
        if self._worker:
            self._worker.stop()
        self._running = False
        self._status_var.set("Stopping…")

    # ── Open viewer_app.py ────────────────────────────────────────────────────
    def _open_viewer(self):
        if not _VIEWER_SCRIPT.exists():
            messagebox.showerror(
                "Viewer Not Found",
                f"viewer_app.py not found at:\n{_VIEWER_SCRIPT}",
                parent=self,
            )
            return
        try:
            subprocess.Popen([sys.executable, str(_VIEWER_SCRIPT)],
                             cwd=str(HERE))
            self._status_var.set("Viewer launched — select color + depth folders in the new window")
            self._log_msg("Launched viewer_app.py ✓")
        except Exception as e:
            self._log_msg(f"⚠ Failed to launch viewer: {e}")
            self._status_var.set("Could not launch viewer — see log")

    # ── Poll queue from PipelineWorker ────────────────────────────────────────
    def _poll_queue(self):
        try:
            while True:
                msg  = self._msg_queue.get_nowait()
                kind = msg["kind"]

                if kind == "log":
                    self._log_msg(msg["text"])

                elif kind == "frame_count":
                    self._progress["maximum"] = msg["count"]

                elif kind == "progress":
                    cur   = msg["current"]
                    total = msg["total"]
                    fps_p = msg["fps"]
                    eta   = msg["eta"]

                    self._progress["value"] = cur
                    self._frame_lbl.config(
                        text=f"Frame {cur:>{len(str(total))}} / {total}"
                    )
                    suffix = (f"  {fps_p:.1f} fr/s  ETA {eta:.0f}s"
                              if fps_p > 0 else "")
                    self._eta_lbl.config(
                        text=f"{cur / total * 100:.1f}%{suffix}"
                    )

                elif kind == "done":
                    fc = msg["frame_count"]
                    self._log_msg(f"✓ Done — {fc} frames @ {TARGET_FPS} FPS")
                    self._log_msg("Click '🖥 Open Viewer' to play the 3D video.")
                    self._status_var.set(f"Complete! {fc} frames ready.")
                    self._running = False
                    self._start_btn.config(state="normal")
                    self._stop_btn.config(state="disabled")
                    self._delete_btn.config(state="normal")

                elif kind == "error":
                    self._log_msg(f"ERROR: {msg['text']}")
                    self._status_var.set("Pipeline failed — see log")
                    self._running = False
                    self._start_btn.config(state="normal")
                    self._stop_btn.config(state="disabled")
                    self._delete_btn.config(state="normal")

                elif kind == "cancelled":
                    self._log_msg("Pipeline stopped by user.")
                    self._status_var.set("Stopped.")
                    self._running = False
                    self._start_btn.config(state="normal")
                    self._stop_btn.config(state="disabled")
                    self._delete_btn.config(state="normal")

        except queue.Empty:
            pass
        self.after(80, self._poll_queue)

    # ── Log helper ────────────────────────────────────────────────────────────
    def _log_msg(self, text: str):
        self._log.config(state="normal")
        ts = time.strftime("%H:%M:%S")
        self._log.insert("end", f"[{ts}]  {text}\n")
        self._log.see("end")
        self._log.config(state="disabled")


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    app.mainloop()
