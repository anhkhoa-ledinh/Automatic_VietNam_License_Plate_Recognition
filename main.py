import argparse
import time
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])) 
import cv2
from process_image.processor import Processor
from process_image.choose_zones import _choose_zones 
import argparse
import time

import cv2

import config
from process_image.choose_zones import _choose_zones
from process_image.processor import Processor


def read_settings():
    cfg = config.load()
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="tên video trong data/")
    ap.add_argument("--start", type=float, help="bắt đầu từ giây thứ mấy")
    ap.add_argument("--every", type=int, help="chạy model 1 khung trong mỗi N khung")
    ap.add_argument("--conf", type=float, help="ngưỡng tin cậy của YOLO")
    ap.add_argument("--choose-zones", action="store_true", help="vẽ lại vùng rồi lưu")
    ap.add_argument("--no-zones", action="store_true", help="bỏ vùng đã lưu")
    ap.add_argument("--save", action="store_true", help="lưu các tùy chọn vừa gõ")
    a = ap.parse_args()

    # gõ gì ở terminal thì đè lên config, không gõ thì giữ config
    for key in ("video", "start", "every", "conf"):
        value = getattr(a, key)
        if value is not None:
            cfg[key] = value

    if a.no_zones:
        cfg["zones"] = []
    if a.choose_zones:
        zones = _choose_zones(f"data/{cfg['video']}", cfg["start"])
        if zones:
            cfg["zones"] = zones

    if a.save or a.choose_zones or a.no_zones:
        config.save(cfg)
        print(f"Đã lưu vào {config.PATH.name}")
    return cfg


def main():
    cfg = read_settings()
    video = f"data/{cfg['video']}"
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cfg["start"] * fps))

    processor = Processor(cfg["zones"], every=cfg["every"], conf=cfg["conf"])
    cv2.namedWindow("ALPR", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ALPR", 1200, 700)

    n, started = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for t in processor.process(frame, n):      # xe vừa kết thúc
            if t.count >= 2:
                print(f"#{t.id}  {t.plate}")
        n += 1
        cv2.imshow("ALPR", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            key = cv2.waitKey(0) & 0xFF            # tạm dừng
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"{n / (time.time() - started):.1f} khung/giây")


if __name__ == "__main__":
    main()