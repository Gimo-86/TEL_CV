import cv2
import numpy as np
import argparse
import time
from collections import deque


def parse_args():
	parser = argparse.ArgumentParser(
		description="Realtime circle detection with optional perspective stabilization.")
	parser.add_argument("--camera-index", type=int, default=0, help="Index of webcam (default 0)")
	parser.add_argument("--width", type=int, default=640, help="Resize width (maintain aspect)")
	parser.add_argument("--stabilize", action="store_true", help="Enable perspective stabilization")
	parser.add_argument("--max-features", type=int, default=500, help="Max ORB features for stabilization")
	parser.add_argument("--min-matches", type=int, default=5, help="Minimum good matches for homography")
	parser.add_argument("--hough-dp", type=float, default=1.2, help="Inverse ratio of accumulator resolution")
	parser.add_argument("--hough-min-dist", type=float, default=40, help="Minimum distance between centers")
	parser.add_argument("--hough-param1", type=float, default=100, help="Upper threshold for internal Canny")
	parser.add_argument("--hough-param2", type=float, default=40, help="Accumulator threshold for circle centers")
	parser.add_argument("--min-radius", type=int, default=5, help="Min circle radius (pixels)")
	parser.add_argument("--max-radius", type=int, default=30, help="Max circle radius (0 disables)")
	parser.add_argument("--no-clahe", action="store_true", help="Disable CLAHE contrast enhancement")
	parser.add_argument("--blur-ksize", type=int, default=5, help="Gaussian blur kernel size (odd number)")
	parser.add_argument("--display-edges", action="store_true", help="Show edge / preprocessed view")
	parser.add_argument("--smooth-h", action="store_true", help="Smooth homography over time")
	return parser.parse_args()


def resize_keep_aspect(frame, target_width):
	h, w = frame.shape[:2]
	if w == target_width:
		return frame
	scale = target_width / float(w)
	new_h = int(h * scale)
	return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)


def preprocess(frame, clahe_enabled=True, blur_ksize=9):
	gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
	if clahe_enabled:
		clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
		gray = clahe.apply(gray)
	if blur_ksize % 2 == 0:
		blur_ksize += 1  # ensure odd
	gray_blur = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
	return gray, gray_blur


def detect_circles(gray_blur, params):
	circles = cv2.HoughCircles(
		gray_blur,
		cv2.HOUGH_GRADIENT,
		dp=params['hough_dp'],
		minDist=params['hough_min_dist'],
		param1=params['hough_param1'],
		param2=params['hough_param2'],
		minRadius=params['min_radius'],
		maxRadius=params['max_radius'] if params['max_radius'] > 0 else 0
	)
	if circles is not None:
		circles = np.uint16(np.around(circles[0, :]))
	return circles


def draw_circles(frame, circles):
	if circles is None:
		return frame
	out = frame.copy()
	for (x, y, r) in circles:
		cv2.circle(out, (x, y), r, (0, 255, 0), 2)
		cv2.circle(out, (x, y), 2, (0, 0, 255), 2)
	return out


def compute_homography(ref_kp, ref_des, kp, des, min_matches):
	if des is None or ref_des is None:
		return None
	bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
	matches = bf.match(ref_des, des)
	if not matches:
		return None
	matches = sorted(matches, key=lambda m: m.distance)
	good = matches[:max(min_matches, int(len(matches) * 0.3))]
	if len(good) < min_matches:
		return None
	ref_pts = np.float32([ref_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
	frame_pts = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
	H, mask = cv2.findHomography(frame_pts, ref_pts, cv2.RANSAC, 5.0)
	return H


def smooth_homography(prev_H, new_H, alpha=0.5):
	if prev_H is None:
		return new_H
	if new_H is None:
		return prev_H
	# Linear blend except last row which should remain [0 0 1]
	blended = alpha * new_H + (1 - alpha) * prev_H
	blended[2] = np.array([0, 0, 1], dtype=blended.dtype)
	return blended


def overlay_info(frame, fps, circle_count, stabilized, show_edges):
	txt = f"FPS:{fps:.1f} Circles:{circle_count} Stabilized:{'Y' if stabilized else 'N'} Edges:{'Y' if show_edges else 'N'}"
	cv2.putText(frame, txt, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
	cv2.putText(frame, "Keys: q=quit r=reset s=toggle stab e=toggle edges", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
				(200, 200, 200), 1)
	return frame


def sort_circles_3x3(circles):
    # sort by y first (row)
    circles = sorted(circles, key=lambda c: c[1])
    rows = np.array_split(circles, 3)
    for i in range(3):
        rows[i] = sorted(rows[i], key=lambda c: c[0])  # sort each row by x
    return [c for row in rows for c in row]


def main():
	args = parse_args()

	cap = cv2.VideoCapture(args.camera_index)
	if not cap.isOpened():
		print("Failed to open camera. Check --camera-index or permission.")
		return

	orb = cv2.ORB_create(nfeatures=args.max_features)
	ref_frame = None
	ref_kp = None
	ref_des = None
	homography = None
	prev_homography = None
	stabilized_active = args.stabilize

	fps_deque = deque(maxlen=30)
	last_time = time.time()

	params = {
		'hough_dp': args.hough_dp,
		'hough_min_dist': args.hough_min_dist,
		'hough_param1': args.hough_param1,
		'hough_param2': args.hough_param2,
		'min_radius': args.min_radius,
		'max_radius': args.max_radius,
	}

	while True:
		ret, frame = cap.read()
		if not ret:
			print("Frame grab failed; ending.")
			break

		frame = resize_keep_aspect(frame, args.width)

		# Establish reference frame for stabilization
		if ref_frame is None and stabilized_active:
			ref_frame = frame.copy()
			gray_ref, gray_ref_blur = preprocess(ref_frame, not args.no_clahe, args.blur_ksize)
			ref_kp, ref_des = orb.detectAndCompute(gray_ref_blur, None)

		# Preprocess current frame
		gray, gray_blur = preprocess(frame, not args.no_clahe, args.blur_ksize)

		display_frame = frame

		if stabilized_active and ref_frame is not None:
			kp, des = orb.detectAndCompute(gray_blur, None)
			H = compute_homography(ref_kp, ref_des, kp, des, args.min_matches)
			if args.smooth_h:
				homography = smooth_homography(prev_homography, H)
			else:
				homography = H if H is not None else homography
			prev_homography = homography
			if homography is not None:
				display_frame = cv2.warpPerspective(frame, homography, (ref_frame.shape[1], ref_frame.shape[0]))
				gray, gray_blur = preprocess(display_frame, not args.no_clahe, args.blur_ksize)

		circles = detect_circles(gray_blur, params)
		circle_count = 0 if circles is None else len(circles)
		circle_vis = draw_circles(display_frame, circles)

		# Optional edge display (Canny on blurred grayscale)
		if args.display_edges:
			edges = cv2.Canny(gray_blur, 100, 200)
			cv2.imshow("edges", edges)

		# FPS calculation
		now = time.time()
		dt = now - last_time
		last_time = now
		fps = 1.0 / dt if dt > 0 else 0
		fps_deque.append(fps)
		avg_fps = sum(fps_deque) / len(fps_deque)

		out = overlay_info(circle_vis, avg_fps, circle_count, stabilized_active and homography is not None, args.display_edges)
		cv2.imshow("circles", out)

		key = cv2.waitKey(1) & 0xFF
		if key == ord('q'):
			break
		elif key == ord('r'):
			# Reset reference
			ref_frame = None
			ref_kp = None
			ref_des = None
			homography = None
			prev_homography = None
			print("Reference reset.")
		elif key == ord('s'):
			stabilized_active = not stabilized_active
			if not stabilized_active:
				homography = None
				prev_homography = None
			print(f"Stabilization {'enabled' if stabilized_active else 'disabled'}.")
		elif key == ord('e'):
			args.display_edges = not args.display_edges
			if not args.display_edges:
				cv2.destroyWindow("edges")
			print(f"Edge display {'enabled' if args.display_edges else 'disabled'}.")

	cap.release()
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()

