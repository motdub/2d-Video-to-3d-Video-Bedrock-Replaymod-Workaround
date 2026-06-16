#!/usr/bin/env python
"""Assemble PNG frames into MP4 videos using imageio-ffmpeg."""

import argparse
from pathlib import Path
import imageio_ffmpeg


def assemble_video(frames_dir: Path, output_path: Path, fps: int, grayscale: bool = False):
    """Convert numbered PNG frames to MP4 video."""
    frames = sorted(frames_dir.glob("frame_*.png"))
    if not frames:
        print(f"No frames found in {frames_dir}")
        return
    
    first_frame = imageio_ffmpeg.imread(str(frames[0]))
    height, width = first_frame.shape[:2]
    
    pix_fmt = 'gray' if grayscale else 'rgb24'
    writer = imageio_ffmpeg.write_frames(str(output_path), (width, height), fps=fps, codec='libx264', quality=8, pix_fmt_in=pix_fmt)
    writer.send(None)
    
    for i, frame_path in enumerate(frames):
        frame = imageio_ffmpeg.imread(str(frame_path))
        writer.send(frame)
        if i % 30 == 0:
            print(f"Assembling frame {i}")
    
    writer.close()
    print(f"Created {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Assemble frames into videos")
    parser.add_argument("--session", type=str, required=True, help="Session directory")
    parser.add_argument("--fps", type=int, default=24, help="Video FPS")
    args = parser.parse_args()
    
    session = Path(args.session)
    
    if (session / "frames").exists():
        assemble_video(session / "frames", session / "original.mp4", args.fps, grayscale=False)
    
    if (session / "depth_frames").exists():
        assemble_video(session / "depth_frames", session / "depth.mp4", args.fps, grayscale=True)


if __name__ == "__main__":
    main()