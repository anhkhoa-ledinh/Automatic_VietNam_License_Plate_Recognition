import tensorflow as tf
import openvino as ov
import numpy as np

CHARS = "0123456789ABCDEFGHKLMNPSTUVXYZ"
BLANK = len(CHARS)


class Recognizer:
    def __init__(self, path):
        self.model = ov.Core().compile_model(path, "CPU")

    def read_many(self, inputs):
        if not inputs:
            return []
        probs = self.model(np.stack(inputs).astype(np.float32))[0]
        texts = []
        for p in probs:
            text, prev = "", BLANK
            for c in p.argmax(-1):
                if c != prev and c != BLANK:
                    text += CHARS[c]
                prev = c
            texts.append(text)
        return texts

    def read(self, x):
        return self.read_many([x])[0]