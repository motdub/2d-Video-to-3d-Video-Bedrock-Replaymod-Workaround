@echo off
REM Screen capture to 3D pipeline orchestrator
REM Usage: run_all.bat <session_name> [fps] [duration]

set PYTHON=C:\Users\Matt\AppData\Local\Programs\Python\Python312\python.exe
set SESSION=%1
if "%SESSION%"=="" set SESSION=session_001
set FPS=%2
if "%FPS%"=="" set FPS=24
set DURATION=%3
if "%DURATION%"=="" set DURATION=10

echo === 3D Depth Pipeline ===
echo Session: %SESSION%
echo FPS: %FPS%
echo Duration: %DURATION% seconds
echo.

if exist depth_anything_small.onnx (
    if exist depth_exe_main.exe (
        echo Using depth_exe_main.exe for inference...
        goto :use_exe
    )
)

echo Step 1: Capturing screen with depth inference...
%PYTHON% capture_pipeline.py --fps %FPS% --duration %DURATION% --output %SESSION%
goto :assemble

:use_exe
echo Step 1: Capturing screen (frames only)...
%PYTHON% capture_pipeline.py --no-depth --fps %FPS% --duration %DURATION% --output %SESSION%
echo Running depth_exe_main.exe on captured frames...
REM The exe should process frames/*.png -> depth_frames/*
REM Adjust path below if your exe has different CLI
if exist %SESSION%\frames (
    REM Run your exe here - adjust CLI args as needed
    echo Note: Configure depth_exe_main.exe path below
    REM depth_exe_main.exe --input %SESSION%\frames --output %SESSION%\depth_frames
    REM For now, using pure Python ONNX fallback:
    %PYTHON% process_onnx.py --input %SESSION%\frames --output %SESSION%\depth_frames --model depth_anything_small.onnx
)

:assemble
echo.
echo Step 2: Assembling videos...
%PYTHON% assemble_videos.py --session %SESSION% --fps %FPS%

echo.
echo Step 3: Opening viewer...
echo Open viewer.html in Chrome and drop original.mp4 and depth.mp4 to view in 3D!
start "" "viewer.html"

echo.
echo Done! Videos saved to: %SESSION%\original.mp4 and %SESSION%\depth.mp4