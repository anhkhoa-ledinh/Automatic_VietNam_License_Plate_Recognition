import cv2

from Models.detector import Detector        
from Models.CRNN_CTCLoss.recognizer import Recognizer
from process_image.preprocess import crop_plate, to_input


class Pipeline:
    def __init__(self , sizes = (1280, 640 ,320) , conf=0.4):
        # self.detector = Detector("Models/yolo26s/best_int8_openvino_model", sizes=sizes , conf=conf)
        self.detector = Detector("Models/yolo26s/best_roi_openvino_model", sizes=sizes, conf=conf)
        
        self.recognizer = Recognizer("Models/CRNN_CTCLoss/crnn_f16.xml")

    def process(self, image):
        canvas, plates = image.copy(), []
        t = max(2, image.shape[1] // 400)

        found = [(b, crop_plate(image, b)) for b in self.detector.detect(image)]
        found = [(b, c) for b, c in found if c.size]
        texts = self.recognizer.read_many([to_input(c) for _, c in found])

        for (box, _), text in zip(found, texts):
            if len(text) < 7:
                text = "?"
            plates.append((box, text))
            x0, y0, x1, y1 = box[:4]
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 255, 0), t)
            cv2.putText(canvas, text, (x0, max(y0 - 10, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, t / 2, (0, 255, 0), t)
        return canvas, plates