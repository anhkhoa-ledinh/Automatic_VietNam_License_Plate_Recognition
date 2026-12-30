"""
Pipeline xử lý từng khung: 
    yolo detected plate -> giữ lại các biển số trong vùng ZONES -> dùng crnn nhận diện chữ 
    -> tracking bouling box theo id -> show.

"""
import cv2
import numpy as np

from pipeline import Pipeline
from process_image.preprocess import crop_plate, to_input
from tracking.tracker import Tracker


class Processor:
    def __init__(self, zones, every=1, conf=0.3):
        self.pipeline = Pipeline(sizes=(1280,), conf=conf)
        self.tracker = Tracker()
        self.ratios, self.every, self.zones = zones, every, None

    def in_zone(self, box):
        center = (float(box[0] + box[2]) / 2, float(box[1] + box[3]) / 2)
        return any(cv2.pointPolygonTest(z, center, False) >= 0 for z in self.zones)

    def detect_and_read(self, frame, n):
        x, y, w, h = self.roi
        found = self.pipeline.detector.detect(frame[y:y+h, x:x+w])
        dets = [(a + x, b + y, c + x, d + y, s) for a, b, c, d, s in found]
        dets = [d for d in dets if self.in_zone(d[:4])]
        
        visible = self.tracker.update([d[:4] for d in dets], n)
        for t, d in zip(visible, dets):
            t.conf = d[4]

        todo = [(t, crop_plate(frame, t.box)) for t in visible if t.count < 6]
        todo = [(t, c) for t, c in todo if c.size]
        texts = self.pipeline.recognizer.read_many([to_input(c) for _, c in todo])
        for (track, _), text in zip(todo, texts):
            track.vote(text)

        for t in visible:                              # lấy lại ID cũ theo biển số
            if t.count < 2:
                continue
            for old in list(self.tracker.tracks):
                if old.id < t.id and old.frame < n and old.plate == t.plate:
                    t.id = old.id
                    t.votes += old.votes
                    self.tracker.tracks.remove(old)
                    break

    def process(self, frame, n):
        """Vẽ lên frame, trả về các xe vừa kết thúc (đã rời vùng hoặc mất dấu)."""
        if self.zones is None:
            h, w = frame.shape[:2]
            self.zones = [np.array([(x * w, y * h) for x, y in z], np.int32)
                          for z in self.ratios]
            
            if self.zones:
                x, y, bw, bh = cv2.boundingRect(np.concatenate(self.zones))
                m = 80                                  # lề (pixel)
                x0, y0 = max(x - m, 0), max(y - m, 0)
                x1, y1 = min(x + bw + m, w), min(y + bh + m, h)
                self.roi = (x0, y0, x1 - x0, y1 - y0)
            else:
                self.roi = (0, 0, w, h)

        if n % self.every == 0:
            self.detect_and_read(frame, n)

        before = list(self.tracker.tracks)
        self.tracker.tick()
        self.tracker.tracks = [t for t in self.tracker.tracks
                               if self.in_zone(t.predict(n))]
        finished = [t for t in before if t not in self.tracker.tracks]
        self.draw(frame, n)
        return finished

    def draw(self, frame, n):
        cv2.polylines(frame, self.zones, True, (255, 0, 0), 4)
        for t in self.tracker.tracks:
            if t.life <= 0:
                continue
            x0, y0, x1, y1 = map(int, t.predict(n))
            color = (0, 255, 0) if t.count >= 2 else (0, 200, 255)
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, 3)
            cv2.putText(frame, f"#{t.id} {t.plate} {t.conf:.2f}", (x0, y0 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)