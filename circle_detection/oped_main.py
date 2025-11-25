import cv2
import numpy as np

# ---------- 參數 ----------
target_rows = 3
target_cols = 3
target_dots = target_rows * target_cols

hough_dp = 1.2
hough_min_dist = 40
hough_param1 = 100
hough_param2 = 40
min_radius = 5
max_radius = 30
blur_ksize = 5
use_adaptive_thresh = True

# ---------- 函數 ----------
def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    if use_adaptive_thresh:
        gray = cv2.adaptiveThreshold(gray, 255,
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV,
                                     11, 2)
    return gray

def detect_circles(gray):
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT,
                               dp=hough_dp,
                               minDist=hough_min_dist,
                               param1=hough_param1,
                               param2=hough_param2,
                               minRadius=min_radius,
                               maxRadius=max_radius)
    if circles is not None:
        circles = np.uint16(np.around(circles[0, :]))
        # 過濾半徑
        circles = [c for c in circles if min_radius <= c[2] <= max_radius]
    return circles

def sort_circles_grid(circles, rows=3, cols=3):
    if len(circles) < rows * cols:
        return circles  # 不足就先回傳原始
    # 按 y 排列成 row
    circles_sorted = sorted(circles, key=lambda c: c[1])
    row_groups = np.array_split(circles_sorted, rows)
    for i in range(rows):
        row_groups[i] = sorted(row_groups[i], key=lambda c: c[0])
    # 只取前 rows*cols 個
    sorted_circles = [c for row in row_groups for c in row][:rows*cols]
    return sorted_circles

def draw_circles(img, circles):
    out = img.copy()
    if circles is not None:
        colors = [(0,255,0), (0,0,255), (255,0,0)]
        for idx, (x,y,r) in enumerate(circles):
            color = colors[idx % len(colors)]
            cv2.circle(out, (x,y), r, color, 2)
            cv2.circle(out, (x,y), 2, color, -1)
    return out

# ---------- 主程式 ----------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = preprocess(frame)
    circles = detect_circles(gray)
    if circles is not None:
        circles = sort_circles_grid(circles, target_rows, target_cols)
    vis = draw_circles(frame, circles)

    # 可選邊緣顯示
    cv2.imshow("Preprocessed", gray)
    cv2.imshow("Detected Circles", vis)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()