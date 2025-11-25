# Realtime Circle Detection

Realtime circle detection with optional perspective stabilization (camera angle compensation) using ORB feature homography.

## Features
- Live webcam capture
- Contrast enhancement (CLAHE) + Gaussian blur
- Circle detection via Hough Transform
- Optional perspective stabilization with ORB + homography and smoothing
- Runtime overlays: FPS, circle count, stabilization state
- Hotkeys for interactive control

## Installation
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r circle_detection/requirements.txt
```

## Usage
```powershell
python circle_detection/main.py --camera-index 0 --width 800 --stabilize --smooth-h --display-edges
```

### Common Arguments
- `--camera-index`: Select camera (default 0)
- `--width`: Resize width maintaining aspect (default 640)
- `--stabilize`: Enable perspective stabilization
- `--smooth-h`: Smooth homography updates
- `--max-features`: ORB features (default 500)
- `--min-matches`: Minimum matches for homography (default 25)
- `--no-clahe`: Disable CLAHE
- `--blur-ksize`: Gaussian blur kernel size (default 9)
- `--display-edges`: Show Canny edge window
- Hough params: `--hough-dp`, `--hough-min-dist`, `--hough-param1`, `--hough-param2`, `--min-radius`, `--max-radius`

## Hotkeys During Run
- `q`: Quit
- `r`: Reset reference (rebuild stabilization base)
- `s`: Toggle stabilization on/off
- `e`: Toggle edge window

## Notes
- Stabilization establishes first frame as reference when enabled; press `r` after scene change.
- If homography fails (insufficient matches), last good transform is reused (or raw frame if none).
- For better calibration, ensure a textured planar surface in view when stabilization initializes.

## Troubleshooting
- "Failed to open camera": Adjust `--camera-index` or close other apps using the camera.
- Poor detection: Tune `--hough-param2` (lower finds more circles; may increase false positives) and `--hough-min-dist`.
- Unstable homography: Increase `--min-matches` or ensure richer features (texture) in reference area.

## Next Ideas
- Add camera intrinsic calibration for lens distortion correction.
- Persist reference frame & ORB descriptors for later sessions.
- Add logging / saving of detected circle positions.
