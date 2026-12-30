import cv2
import numpy as np


def _choose_zones(path, start=0):
    """Vẽ vùng bằng chuột, trả về toạ độ theo tỉ lệ 0..1."""
    ZONES, points = [], []

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))

    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    ok, frame = cap.read()
    cap.release()
    assert ok, "Không đọc được video"
    img = cv2.resize(frame, (1200, 1200 * frame.shape[0] // frame.shape[1]))
    H, W = img.shape[:2]

    cv2.namedWindow("zone")
    cv2.setMouseCallback("zone", click)
    print("Bấm trái: thêm đỉnh | u: bỏ đỉnh cuối | n: xong 1 vùng | q: kết thúc")

    while True:
        view = img.copy()
        for z in ZONES + ([points] if points else []):
            cv2.polylines(view, [np.array(z, np.int32)], True, (255, 0, 0), 2)
        for p in points:
            cv2.circle(view, p, 5, (0, 0, 255), -1)
        cv2.imshow("zone", view)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("u") and points:
            points.pop()
        if key in (ord("n"), ord("q")) and len(points) >= 3:
            ZONES.append(points.copy())
            points.clear()
        if key == ord("q"):
            break
    cv2.destroyWindow("zone")

    return [[(round(x / W, 3), round(y / H, 3)) for x, y in z] for z in ZONES]