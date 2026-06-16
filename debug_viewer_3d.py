#!/usr/bin/env python
"""
DISPLACE-MINECRAFT — Desktop 3D Depth Viewer
Opens a native desktop window showing the color image texture-mapped onto a
subdivided plane, with each vertex displaced in Z by the depth map value.

An on-screen slider lets you exaggerate or flatten the depth in real-time.
Keyboard: + / -  to nudge strength,  R to reset,  Q to quit.

Usage:
    py debug_viewer_3d.py
    py debug_viewer_3d.py --color DEBUG_color.png --depth DEBUG_depth.png
    py debug_viewer_3d.py --color img.png --depth depth.png --strength 0.5 --segments 256
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:
    print("ERROR: Pillow not installed. Run: pip install Pillow", flush=True)
    sys.exit(1)

try:
    import pyvista as pv
except ImportError:
    print("ERROR: PyVista not installed. Run: pip install pyvista", flush=True)
    sys.exit(1)

BASE_DIR = Path(__file__).parent.resolve()

# Slider range
STRENGTH_MIN     = 0.0
STRENGTH_MAX     = 3.0
STRENGTH_STEP    = 0.05   # keyboard +/- nudge amount

# ─────────────────────────────────────────────────────────────────────────────


def load_image_rgb(path: Path) -> np.ndarray:
    """Load any image as uint8 RGB numpy array."""
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_image_gray_f32(path: Path) -> np.ndarray:
    """Load any image as float32 grayscale in [0, 1]."""
    img = Image.open(path).convert("L")
    return np.array(img, dtype=np.float32) / 255.0


def build_mesh_data(
    color_path: Path,
    depth_path: Path,
    seg_x: int = 0,
    seg_y: int = 0,
    strength: float = 0.4,
):
    """
    Build a StructuredGrid and return it together with the raw per-vertex
    depth values and the base XY positions so the slider can update Z in-place.

    seg_x / seg_y == 0  ->  use the color image's pixel dimensions.
    """
    print(f"Loading color : {color_path}", flush=True)
    color_img = load_image_rgb(color_path)
    h_c, w_c = color_img.shape[:2]

    print(f"Loading depth : {depth_path}", flush=True)
    depth_img = load_image_gray_f32(depth_path)

    aspect = w_c / h_c

    nx = (seg_x if seg_x > 0 else w_c)
    ny = (seg_y if seg_y > 0 else h_c)

    print(f"Grid resolution: {nx}x{ny} vertices", flush=True)

    u = np.linspace(0.0, 1.0, nx, dtype=np.float32)
    v = np.linspace(0.0, 1.0, ny, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)   # (ny, nx)

    # World XY
    x_flat = ((uu - 0.5) * aspect).ravel(order="C").astype(np.float64)
    y_flat = ((vv - 0.5)         ).ravel(order="C").astype(np.float64)

    # Sample depth at each vertex
    px = np.clip((uu * (depth_img.shape[1] - 1)).astype(np.int32), 0, depth_img.shape[1] - 1)
    py = np.clip((vv * (depth_img.shape[0] - 1)).astype(np.int32), 0, depth_img.shape[0] - 1)
    depth_values = depth_img[py, px].ravel(order="C").astype(np.float32)  # (N,)

    # Initial Z displacement
    z_flat = ((depth_values - 0.5) * strength).astype(np.float64)

    # Build StructuredGrid
    grid = pv.StructuredGrid()
    grid.dimensions = (nx, ny, 1)
    grid.points = np.column_stack([x_flat, y_flat, z_flat])

    # Per-vertex RGB colors
    cx = np.clip((uu * (w_c - 1)).astype(np.int32), 0, w_c - 1)
    cy = np.clip((vv * (h_c - 1)).astype(np.int32), 0, h_c - 1)
    rgb_flat = color_img[cy.ravel(), cx.ravel()]   # (N, 3) uint8
    grid.point_data["RGB"] = rgb_flat

    print(f"Mesh built: {nx}x{ny} vertices, Z strength={strength:.3f}", flush=True)

    return grid, x_flat, y_flat, depth_values


def main():
    parser = argparse.ArgumentParser(
        description="Desktop 3D depth-displaced image viewer (PyVista)"
    )
    parser.add_argument("--color",    default=None,
                        help="Color image path (default: DEBUG_color.png next to script)")
    parser.add_argument("--depth",    default=None,
                        help="Depth map path  (default: DEBUG_depth.png next to script)")
    parser.add_argument("--strength", type=float, default=0.4,
                        help="Initial displacement strength (default: 0.4)")
    parser.add_argument("--segments", type=int, default=0,
                        help="Grid vertices per axis (default: 0 = match image pixel dimensions)")
    args = parser.parse_args()

    color_path = Path(args.color) if args.color else BASE_DIR / "DEBUG_color.png"
    depth_path = Path(args.depth) if args.depth else BASE_DIR / "DEBUG_depth.png"

    # ── Auto-generate DEBUG files from DEBUG.png if missing ──────────────────
    using_defaults = (args.color is None and args.depth is None)
    if using_defaults and (not color_path.exists() or not depth_path.exists()):
        debug_input = BASE_DIR / "DEBUG.png"
        model_path  = BASE_DIR / "depth_anything_small.onnx"
        test_script = BASE_DIR / "test_single_image.py"

        if not debug_input.exists():
            print("ERROR: DEBUG_color.png / DEBUG_depth.png not found and no DEBUG.png to generate from.", flush=True)
            print("       Run 'Test Single Image' from launcher.py first, or supply --color / --depth.", flush=True)
            sys.exit(1)
        if not model_path.exists():
            print(f"ERROR: ONNX model not found: {model_path}", flush=True)
            print("       Run download_model.py first.", flush=True)
            sys.exit(1)
        if not test_script.exists():
            print(f"ERROR: test_single_image.py not found: {test_script}", flush=True)
            sys.exit(1)

        print(f"DEBUG images missing — running AI depth inference on {debug_input.name}…", flush=True)
        result = subprocess.run(
            [sys.executable, str(test_script),
             "--input", str(debug_input),
             "--model", str(model_path)],
            cwd=str(BASE_DIR),
        )
        if result.returncode != 0:
            print("ERROR: AI depth inference failed — check output above.", flush=True)
            sys.exit(1)
        print("AI depth inference complete. Loading results…", flush=True)

    if not color_path.exists():
        print(f"ERROR: color image not found: {color_path}", flush=True)
        sys.exit(1)
    if not depth_path.exists():
        print(f"ERROR: depth image not found: {depth_path}", flush=True)
        sys.exit(1)

    # ── Build mesh ───────────────────────────────────────────────────────────
    mesh, x_flat, y_flat, depth_values = build_mesh_data(
        color_path, depth_path,
        seg_x=args.segments,
        seg_y=args.segments,
        strength=args.strength,
    )

    initial_strength = float(args.strength)

    # ── PyVista plotter ──────────────────────────────────────────────────────
    pv.set_plot_theme("dark")
    pl = pv.Plotter(title="DISPLACE — 3D Depth Viewer", window_size=(1280, 720))
    pl.background_color = "#0a0a18"

    actor = pl.add_mesh(
        mesh,
        scalars="RGB",
        rgb=True,
        show_edges=False,
        smooth_shading=True,
        lighting=False,
    )

    res_label = f"segments {args.segments}" if args.segments > 0 else "full res"

    # HUD text actor — stored so we can update it
    hud_actor = pl.add_text(
        f"Depth Strength: {initial_strength:.2f}   {res_label}",
        position="upper_left",
        font_size=10,
        color="#e94560",
        name="hud",
    )
    pl.add_text(
        "Drag slider to adjust depth   |   +/- keys to nudge   |   R to reset   |   Q to quit",
        position="lower_left",
        font_size=8,
        color="#555577",
    )

    # ── Shared mutable state for the slider / key callbacks ──────────────────
    state = {"strength": initial_strength}

    def _apply_strength(new_strength: float):
        """Recompute Z in-place and re-render. No mesh rebuild needed."""
        new_strength = float(np.clip(new_strength, STRENGTH_MIN, STRENGTH_MAX))
        state["strength"] = new_strength
        z_new = ((depth_values - 0.5) * new_strength).astype(np.float64)
        mesh.points = np.column_stack([x_flat, y_flat, z_new])
        # Update HUD
        pl.add_text(
            f"Depth Strength: {new_strength:.2f}   {res_label}",
            position="upper_left",
            font_size=10,
            color="#e94560",
            name="hud",      # same name -> replaces the previous text actor
        )
        pl.render()

    # ── On-screen slider widget ───────────────────────────────────────────────
    pl.add_slider_widget(
        callback=_apply_strength,
        rng=[STRENGTH_MIN, STRENGTH_MAX],
        value=initial_strength,
        title="Depth Strength",
        pointa=(0.25, 0.06),   # left anchor  (normalised window coords)
        pointb=(0.75, 0.06),   # right anchor
        style="modern",
        color="#e94560",
        pass_widget=False,
    )

    # ── Keyboard shortcuts ────────────────────────────────────────────────────
    def _nudge_up():
        _apply_strength(state["strength"] + STRENGTH_STEP)

    def _nudge_down():
        _apply_strength(state["strength"] - STRENGTH_STEP)

    def _reset():
        _apply_strength(initial_strength)

    pl.add_key_event("plus",  _nudge_up)
    pl.add_key_event("equal", _nudge_up)    # unshifted + on most keyboards
    pl.add_key_event("minus", _nudge_down)
    pl.add_key_event("r",     _reset)
    pl.add_key_event("R",     _reset)

    # Nice default camera angle
    pl.camera_position = "iso"
    pl.camera.elevation = 20
    pl.reset_camera()

    print("Opening 3D viewer…", flush=True)
    print(f"  Drag the on-screen slider to change depth exaggeration", flush=True)
    print(f"  Keyboard:  +/-  nudge   R  reset to {initial_strength:.2f}   Q  quit", flush=True)
    pl.show()


if __name__ == "__main__":
    main()
