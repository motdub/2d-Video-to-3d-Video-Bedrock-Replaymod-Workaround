"""
_build_imgproc.py  —  DISPLACE USE EDITION 2
=============================================
Auto-detects a C compiler and builds _imgproc.c into a platform shared library
(_imgproc.dll on Windows, _imgproc.so on Linux/macOS).

Cached: only recompiles if the .c source is newer than the existing .dll/.so.
Called automatically by _depth_worker.py — can also be run standalone.

Usage:
    python _build_imgproc.py          # build / rebuild if needed
    python _build_imgproc.py --force  # always recompile
"""

import os
import subprocess
import sys
import shutil
from pathlib import Path

HERE   = Path(__file__).parent.resolve()
SRC    = HERE / "_imgproc.c"
OUT_WIN  = HERE / "_imgproc.dll"
OUT_UNIX = HERE / "_imgproc.so"
OUT    = OUT_WIN if sys.platform == "win32" else OUT_UNIX


def _needs_rebuild() -> bool:
    if not OUT.exists():
        return True
    return SRC.stat().st_mtime > OUT.stat().st_mtime


def _try_gcc() -> list[str] | None:
    """Return GCC command list if gcc/mingw is available."""
    for gcc in ["gcc", "gcc.exe", "x86_64-w64-mingw32-gcc"]:
        if shutil.which(gcc):
            flags = [
                gcc, "-O3", "-march=native", "-ffast-math",
                "-shared", "-fPIC",
                str(SRC), "-o", str(OUT),
            ]
            if sys.platform == "win32":
                flags.append("-lm")
            return flags
    return None


def _try_cl() -> list[str] | None:
    """Return MSVC cl.exe command list if available."""
    cl = shutil.which("cl")
    if not cl:
        return None
    return [
        cl,
        "/O2", "/arch:AVX2", "/GL",
        "/LD",                          # build DLL
        f"/Fe{OUT}",                    # output name
        str(SRC),
    ]


def _try_clang() -> list[str] | None:
    """Return clang command list if available."""
    clang = shutil.which("clang")
    if not clang:
        return None
    return [
        clang, "-O3", "-march=native", "-ffast-math",
        "-shared", "-fPIC",
        str(SRC), "-o", str(OUT),
    ]


def build(force: bool = False, verbose: bool = False) -> bool:
    """
    Compile _imgproc.c → shared library.

    Returns True on success, False on failure.
    The caller should fall back to pure-numpy if this returns False.
    """
    if not SRC.exists():
        print(f"[build_imgproc] Source not found: {SRC}", file=sys.stderr)
        return False

    if not force and not _needs_rebuild():
        if verbose:
            print(f"[build_imgproc] Up to date: {OUT}")
        return True

    # Try compilers in order of preference
    cmd = _try_gcc() or _try_clang() or _try_cl()

    if cmd is None:
        print(
            "[build_imgproc] No C compiler found (tried gcc, clang, cl.exe).\n"
            "  Install MinGW-w64 (Windows) or GCC/clang (Linux/macOS) to enable\n"
            "  C-accelerated preprocessing. Falling back to numpy.",
            file=sys.stderr,
        )
        return False

    compiler_name = Path(cmd[0]).name
    if verbose:
        print(f"[build_imgproc] Compiling with {compiler_name}…")
        print(f"[build_imgproc] {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(HERE),
        )
        if result.returncode != 0:
            print(f"[build_imgproc] Compilation FAILED (rc={result.returncode}):",
                  file=sys.stderr)
            if result.stderr:
                print(result.stderr[:2000], file=sys.stderr)
            if result.stdout:
                print(result.stdout[:2000], file=sys.stderr)
            # Remove partial output
            if OUT.exists():
                OUT.unlink()
            return False

        if verbose:
            print(f"[build_imgproc] ✓ Built {OUT.name}  ({OUT.stat().st_size // 1024} KB)")
        return True

    except Exception as e:
        print(f"[build_imgproc] Exception during build: {e}", file=sys.stderr)
        return False


def load_lib():
    """
    Build (if needed) and load the shared library via ctypes.

    Returns a ctypes.CDLL object on success, or None if unavailable.
    Sets up argtypes and restype for both exported functions.
    """
    import ctypes

    if not build(verbose=False):
        return None

    if not OUT.exists():
        return None

    try:
        lib = ctypes.CDLL(str(OUT))
    except OSError as e:
        print(f"[build_imgproc] Failed to load {OUT.name}: {e}", file=sys.stderr)
        return None

    # ── normalize_hwc_to_chw(uint8* src, float* dst, int h, int w) ──
    lib.normalize_hwc_to_chw.restype  = None
    lib.normalize_hwc_to_chw.argtypes = [
        ctypes.c_void_p,   # src  (uint8*)
        ctypes.c_void_p,   # dst  (float*)
        ctypes.c_int,      # h
        ctypes.c_int,      # w
    ]

    # ── normalize_depth_u8(float* src, uint8* dst, int n) ──
    lib.normalize_depth_u8.restype  = None
    lib.normalize_depth_u8.argtypes = [
        ctypes.c_void_p,   # src  (float*)
        ctypes.c_void_p,   # dst  (uint8*)
        ctypes.c_int,      # n
    ]

    return lib


# ── Standalone entry point ────────────────────────────────────────────────────
if __name__ == "__main__":
    force = "--force" in sys.argv
    ok = build(force=force, verbose=True)
    sys.exit(0 if ok else 1)
