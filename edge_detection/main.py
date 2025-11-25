"""Realtime Edge Detection Tool.

Features:
 - Webcam (or video/file) capture
 - Algorithms: canny, sobel, laplacian
 - Interactive trackbars for Canny thresholds & kernel size
 - FPS overlay
 - Optional output video recording (processed edges)

Usage examples:
  python edge_detection/main.py --algo canny
  python edge_detection/main.py --algo sobel --source 1 --width 1280 --height 720
  python edge_detection/main.py --algo canny --record out_edges.mp4 --fourcc mp4v
  python edge_detection/main.py --file sample.mp4 --algo laplacian

Press 'q' or ESC to quit. Press 'r' to reset trackbars.
"""

import argparse
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def process_frame(frame: np.ndarray, algo: str, t1: int, t2: int, ksize: int) -> np.ndarray:
	"""Apply selected edge detection algorithm to BGR frame.

	Args:
		frame: BGR image.
		algo: 'canny' | 'sobel' | 'laplacian'.
		t1, t2: thresholds for Canny (ignored for others).
		ksize: kernel size for Sobel/Laplacian (odd, > 1).

	Returns:
		Edge image (single-channel uint8).
	"""
	gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
	if algo == "canny":
		edges = cv2.Canny(gray, t1, t2)
		return edges
	if algo == "sobel":
		# Ensure valid odd kernel size (OpenCV requirement for Sobel >1)
		if ksize < 3:
			ksize = 3
		if ksize % 2 == 0:
			ksize += 1
		gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
		gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
		mag = cv2.magnitude(gx, gy)
		mag = np.clip(mag / (mag.max() + 1e-9) * 255, 0, 255).astype(np.uint8)
		return mag
	if algo == "laplacian":
		if ksize < 3:
			ksize = 3
		if ksize % 2 == 0:
			ksize += 1
		lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
		lap = np.absolute(lap)
		lap = np.clip(lap / (lap.max() + 1e-9) * 255, 0, 255).astype(np.uint8)
		return lap
	raise ValueError(f"Unsupported algorithm: {algo}")


def build_arg_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description="Realtime Edge Detection Tool")
	source_group = p.add_mutually_exclusive_group()
	source_group.add_argument("--source", type=int, default=0, help="Camera index (default: 0)")
	source_group.add_argument("--file", type=str, help="Video file path instead of camera")
	p.add_argument("--algo", choices=["canny", "sobel", "laplacian"], default="sobel", help="Edge algorithm")
	p.add_argument("--width", type=int, help="Force capture width")
	p.add_argument("--height", type=int, help="Force capture height")
	p.add_argument("--record", type=str, help="Output video file path to record processed edges")
	p.add_argument("--fourcc", type=str, default="XVID", help="FourCC for recording (default: XVID)")
	p.add_argument("--fps", type=float, default=30.0, help="Recording FPS (default: 30.0)")
	return p


def init_capture(args: argparse.Namespace) -> cv2.VideoCapture:
	if args.file:
		cap = cv2.VideoCapture(args.file)
	else:
		cap = cv2.VideoCapture(args.source, cv2.CAP_DSHOW)
	if args.width:
		cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
	if args.height:
		cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
	return cap


def init_writer(path: str, fourcc: str, fps: float, frame_size: Tuple[int, int]) -> cv2.VideoWriter:
	code = cv2.VideoWriter_fourcc(*fourcc)
	return cv2.VideoWriter(path, code, fps, frame_size, isColor=False)


def reset_trackbars(algo: str):
	if algo == "canny":
		cv2.setTrackbarPos("T1", "Controls", 50)
		cv2.setTrackbarPos("T2", "Controls", 150)
	else:
		cv2.setTrackbarPos("Kernel", "Controls", 3)


def main():
	args = build_arg_parser().parse_args()

	cap = init_capture(args)
	if not cap.isOpened():
		raise SystemExit("Failed to open video source.")

	cv2.namedWindow("Edges", cv2.WINDOW_NORMAL)
	cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
	cv2.namedWindow("Controls", cv2.WINDOW_NORMAL)

	# Trackbars differ by algorithm
	if args.algo == "canny":
		cv2.createTrackbar("T1", "Controls", 50, 500, lambda v: None)
		cv2.createTrackbar("T2", "Controls", 150, 500, lambda v: None)
	else:
		cv2.createTrackbar("Kernel", "Controls", 3, 15, lambda v: None)

	writer = None
	if args.record:
		out_path = Path(args.record)
		out_path.parent.mkdir(parents=True, exist_ok=True)
		# Determine frame size from a dummy read
		ret, test_frame = cap.read()
		if not ret:
			raise SystemExit("Failed to read initial frame for writer setup.")
		height, width = test_frame.shape[:2]
		# Rewind if file source
		if args.file:
			cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
		writer = init_writer(str(out_path), args.fourcc, args.fps, (width, height))

	prev_time = time.time()
	frame_counter = 0
	fps_display = 0.0

	while True:
		ret, frame = cap.read()
		if not ret:
			break  # End of stream or failure

		# Get parameters from trackbars
		if args.algo == "canny":
			t1 = cv2.getTrackbarPos("T1", "Controls")
			t2 = cv2.getTrackbarPos("T2", "Controls")
			ksize = 3  # Unused for Canny
		else:
			t1 = 0
			t2 = 0
			ksize = cv2.getTrackbarPos("Kernel", "Controls") or 3

		edges = process_frame(frame, args.algo, t1, t2, ksize)

		# FPS calculation every 10 frames
		frame_counter += 1
		if frame_counter >= 10:
			now = time.time()
			fps_display = frame_counter / (now - prev_time)
			prev_time = now
			frame_counter = 0

		# Overlay FPS on original frame
		disp = frame.copy()
		cv2.putText(disp, f"FPS: {fps_display:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
		cv2.putText(disp, f"Algo: {args.algo}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

		cv2.imshow("Original", disp)
		cv2.imshow("Edges", edges)

		if writer is not None:
			writer.write(edges)

		key = cv2.waitKey(1) & 0xFF
		if key in (ord('q'), 27):  # 'q' or ESC
			break
		if key == ord('r'):
			reset_trackbars(args.algo)

	cap.release()
	if writer is not None:
		writer.release()
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()

