## Realtime Edge Detection Tool

`edge_detection/main.py` provides a realtime edge detection utility using OpenCV.

### Features
- Capture from webcam (`--source`) or video file (`--file`)
- Algorithms: `canny`, `sobel`, `laplacian`
- Interactive trackbars (thresholds for Canny, kernel size for others)
- FPS overlay on original feed
- Optional recording of processed edge frames (`--record`)

### Installation
Ensure dependencies are installed:

```powershell
pip install -r requirements.txt
```

### Usage Examples

Webcam with Canny (default):
```powershell
python edge_detection/main.py --algo canny
```

Webcam index 1, Sobel, HD resolution:
```powershell
python edge_detection/main.py --algo sobel --source 1 --width 1280 --height 720
```

Process a video file with Laplacian:
```powershell
python edge_detection/main.py --file sample.mp4 --algo laplacian
```

Record processed edges to MP4:
```powershell
python edge_detection/main.py --algo canny --record out_edges.mp4 --fourcc mp4v --fps 25
```

### Controls
- Press `q` or `ESC` to quit
- Press `r` to reset trackbars

### Notes
- For Sobel/Laplacian kernel size trackbar, only odd sizes > 1 are used; even values auto-adjust.
- Recording writes single-channel edge frames; some players may expect grayscale interpretation.
- If performance is low, reduce frame size (`--width`/`--height`) or algorithm complexity.

### Next Improvements (Optional)
- Add multi-threaded capture for lower latency
- Add GUI toggles for algorithm switching without restart
- Add histogram equalization pre-processing toggle
