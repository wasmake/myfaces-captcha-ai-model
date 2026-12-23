"""Usage: python inferenceModel.py <folder of images named after their text>"""
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort
from mltu.configs import BaseModelConfigs


class ImageToWordModel:
    def __init__(self, model_path, char_list):
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.char_list = char_list

    def predict(self, image):
        height, width = self.input.shape[1:3]
        if image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height))
        probs = self.session.run(None, {self.input.name: image[None].astype(np.float32)})[0][0]
        # The class after the last character means "no character".
        return "".join(self.char_list[i] for i in probs.argmax(-1) if i < len(self.char_list))


if __name__ == "__main__":
    configs = BaseModelConfigs.load("model/configs.yaml")
    model = ImageToWordModel(os.path.join(configs.model_path, "model.onnx"), configs.vocab)
    folder = sys.argv[1] if len(sys.argv) > 1 else "dataset"
    files = [f for f in sorted(os.listdir(folder)) if f.endswith(".png")]
    wrong = 0
    for f in files:
        label, text = f[:-4], model.predict(cv2.imread(os.path.join(folder, f)))
        if text != label:
            wrong += 1
            print(f"{label} -> {text}")
    print(f"{len(files) - wrong}/{len(files)} exact ({(len(files) - wrong) / len(files):.2%})")
