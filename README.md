# DISPLACE — 2D Video to 3D Video  
### Bedrock / Replaymod Workaround

Convert any Minecraft (or other) screen-recording into a real-time, interactive **3D depth-displaced point-cloud video** using AI depth estimation — no dedicated GPU required for processing.

---

## Tested Hardware

| Component | Specification |
|-----------|--------------|
| CPU | 16-core processor |
| GPU | NVIDIA RTX 4070 — 8 GB VRAM |
| Storage | SSD (required for smooth real-time playback) |
| RAM | 16 GB |

> ⚠️ An SSD is **required** for real-time playback. A spinning hard drive will not keep up with the rolling frame buffer.

---

## Prerequisites

### 1 · Python 3.10 or newer
Download from [https://www.python.org/downloads/](https://www.python.org/downloads/)

> ⚠️ **During installation, tick "Add Python to PATH"** before clicking Install.

Verify installation:
```powershell
python --version
```

---

### 2 · ffmpeg (must be added to PATH)

1. Download the latest **ffmpeg Windows build** from [https://ffmpeg.org/download.html](https://ffmpeg.org/download.html) (choose a "Windows builds" link such as gyan.dev or BtbN)
2. Extract the archive to a permanent location, e.g. `C:\ffmpeg\`
3. Add `C:\ffmpeg\bin` to your **System Environment Variable — PATH**:
   - Open **Start → Search "Environment Variables" → Edit the system environment variables**
   - Click **Environment Variables…**
   - Under **System variables**, select **Path** and click **Edit**
   - Click **New** and paste `C:\ffmpeg\bin`
   - Click **OK** on every dialog

Verify installation:
```powershell
ffmpeg -version
```

---

### 3 · Python packages

Open PowerShell in the project root and run:

```powershell
pip install numpy pillow pyvista onnxruntime
```

| Package | Purpose |
|---------|---------|
| `numpy` | Array math for depth + colour data |
| `pillow` | Image reading/writing (JPEG, PNG) |
| `pyvista` | Real-time 3D desktop viewer (VTK wrapper) |
| `onnxruntime` | CPU inference for the Depth Anything V2 model |

---

### 4 · Depth Anything V2 ONNX Model

The model file **`depth_anything_small.onnx`** is **included in this repository** at the root of the project.  
If for any reason the file is missing, follow these steps:

1. Go to: [https://github.com/fabio-sim/Depth-Anything-ONNX/releases/tag/v2.0.0](https://github.com/fabio-sim/Depth-Anything-ONNX/releases/tag/v2.0.0)
2. Download the file named **`depth_anything_v2_vits.onnx`**
3. **Rename** it to: `depth_anything_small.onnx`
4. **Place** it in: `C:\DISPLACE-MINECRAFT\` (the project root — **not** inside `USE EDITION 2\`)

---

## Folder Structure

```
C:\DISPLACE-MINECRAFT\
│
├── depth_anything_small.onnx        ← AI model (MUST be here, in the root)
│
├── USE EDITION 2\                   ← Main application folder
│   ├── app.py                       ← Entry point — run this
│   ├── pipeline.py                  ← Frame extraction + depth processing
│   ├── viewer_app.py                ← Real-time 3D point-cloud viewer
│   ├── _depth_worker.py             ← Parallel CPU depth worker
│   ├── _imgproc.dll                 ← Native image processing helper
│   ├── install_deps.py              ← Dependency installer helper
│   └── output\                      ← Generated frames (auto-created)
│       ├── color\                   ← color_1.jpg … color_N.jpg
│       └── depth\                   ← depth_1.png … depth_N.png
│
├── sessions\                        ← Pipeline session data (auto-created)
└── ffmpeg_temp\                     ← Temporary ffmpeg files (auto-created)
```

---

## OBS Recording Requirements

Your input video **must** be recorded with these exact settings in OBS:

| Setting | Required Value |
|---------|----------------|
| **Frame Rate** | **24 FPS exactly** — do **NOT** use 23.976, 29.97, or any other rate |
| **Resolution** | **1280 × 720 (720p)** |
| **Crop** | The Windows task bar and the **top of the screen must be cropped out** — record only the Minecraft window content |
| **Container** | MP4 recommended |

> Setting OBS to exactly **24 FPS**: In OBS, go to **Settings → Video → Common FPS Values → 24**.  
> Do not use "Fraction" mode unless you type `24/1` exactly.

---

## Getting Started

### Step 1 — Download the project

Click **Code → Download ZIP** on GitHub, then extract to `C:\DISPLACE-MINECRAFT\`.  
Or clone directly:
```powershell
git clone https://github.com/motdub/2d-Video-to-3d-Video-Bedrock-Replaymod-Workaround.git "C:\DISPLACE-MINECRAFT"
```

### Step 2 — Install dependencies

```powershell
pip install numpy pillow pyvista onnxruntime
```

### Step 3 — Verify the ONNX model is present

Confirm this file exists:
```
C:\DISPLACE-MINECRAFT\depth_anything_small.onnx
```
If it is missing, follow the **Depth Anything V2 ONNX Model** section above.

### Step 4 — Open the USE EDITION 2 folder in PowerShell

```powershell
cd "C:\DISPLACE-MINECRAFT\USE EDITION 2"
```

### Step 5 — Run the application

```powershell
.\app.py
```

Or if that does not work:
```powershell
python app.py
```

### Step 6 — Select your input video

A file dialog will appear. Select your pre-recorded OBS video file (MP4, recorded at **exactly 24 FPS, 720p**).

The pipeline will:
1. Extract all frames from the video using ffmpeg
2. Generate AI depth maps for every frame using all available CPU cores in parallel
3. Open the real-time 3D viewer once processing is complete

---

## Viewer Controls

Once the 3D viewer opens, use these on-screen sliders:

| Slider | Function |
|--------|---------|
| **PAUSE \| PLAY** | Drag right to play, drag left to pause |
| **FPS** | Playback speed — integer 1–24 frames per second |
| **Depth** | Depth displacement strength (0.0 – 3.0) |
| **Rot X** | Camera pitch / tilt up-down (-90° to +90°) |
| **Rot Y** | Camera roll (-180° to +180°) |
| **Rot Z** | Camera azimuth / yaw (-180° to +180°) |
| **RESET ROT** | Snap camera back to default rotation |
| **Frame** | Manual scrubber — drag to any frame |

> **Tip:** Left-click drag on the 3D view while playing to orbit the camera freely.  
> The rotation sliders re-lock when you pause.

---

## Performance Notes

- Processing speed scales with CPU core count. A 16-core CPU processes approximately 2–4 frames per second per worker.
- The viewer uses a **rolling 300-frame RAM buffer** — it loads ahead while you watch, so videos of any length (10+ minutes) play smoothly.
- If your GPU cannot maintain the target FPS, the player automatically **skips frames** to stay in real-time without stuttering.

---

## Troubleshooting

| Problem | Solution |
|---------|---------|
| `ffmpeg not found` | Ensure `C:\ffmpeg\bin` is in your system PATH and restart PowerShell |
| `ONNX model not found` | Confirm `depth_anything_small.onnx` is in `C:\DISPLACE-MINECRAFT\` (the root) |
| `pip install` fails | Run PowerShell as Administrator, or add `--user` flag |
| Viewer is very slow | Use an SSD. Reduce FPS slider to 1–5. |
| Video appears upside-down | Ensure you are using the latest `viewer_app.py` from this repository |

---

## License & Copyright

© 2024–2026. All rights reserved.

**You are not allowed to modify, distribute, or sell this software or its source code without explicit written permission from the author.**

This software is provided for personal use only. Redistribution in any form — including modified versions, forks, repacked distributions, or commercial use — is strictly prohibited without prior written consent from the original author.

For permission requests, contact the repository owner at: [https://github.com/motdub](https://github.com/motdub)
