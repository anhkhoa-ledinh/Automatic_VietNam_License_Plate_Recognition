import cv2
import numpy as np 

def to_input(img):
    h , w = img.shape[:2]
    img = cv2.resize(img , (round((w * 96 ) / h) , 96) , interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img , cv2.COLOR_BGR2GRAY)

    s = min(64 / gray.shape[0], 128 / gray.shape[1])     # giữ tỉ lệ
    size = (max(1, round(gray.shape[1] * s)), max(1, round(gray.shape[0] * s)))
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    canvas = np.full((64, 128), 255, np.float32)     
    canvas[:gray.shape[0], :gray.shape[1]] = gray
    return canvas[..., None]      

def crop_plate(image, box, margin=0.04):
    x0, y0, x1, y1 = box[:4]
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    return image[max(int(y0 - my), 0):int(y1 + my),
                 max(int(x0 - mx), 0):int(x1 + mx)]