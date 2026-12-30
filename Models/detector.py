from ultralytics import YOLO


class Detector:
    def __init__(self, path, sizes=(1280, 640, 320), conf=0.7):
        self.model = YOLO(path)
        self.sizes = sizes
        self.conf = conf

    def detect(self, image):
        for size in self.sizes:
            r = self.model.predict(image, imgsz=size, conf=self.conf, verbose=False)[0]
            if len(r.boxes):
                break
        return [(*map(int, xyxy), conf)
                for xyxy, conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]