"""Usage: python inferenceModel.py <folder of images named after their text>"""
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort
from mltu.configs import BaseModelConfigs

# Below this confidence, or when a letter is cut, the caller should ask for another captcha.
MIN_CONFIDENCE = 0.9
CUT = "_"  # the model writes this where a letter is cut by the right border


class ImageToWordModel:
    def __init__(self, model_path, char_list, min_confidence=MIN_CONFIDENCE):
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.char_list = char_list
        self.min_confidence = min_confidence

    def read(self, image):
        """Best guess, with "_" for a cut letter, and its confidence (the least sure character, 0 to 1)."""
        height, width = self.input.shape[1:3]
        if image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height))
        probs = self.session.run(None, {self.input.name: image[None].astype(np.float32)})[0][0]
        # The class after the last character means "no character".
        text = "".join(self.char_list[i] for i in probs.argmax(-1) if i < len(self.char_list))
        return text, float(probs.max(-1).min())

    def predict(self, image):
        """The text, or None when it is not reliable: ask for a new captcha."""
        text, confidence = self.read(image)
        if CUT in text or len(text) < 5 or confidence < self.min_confidence:
            return None
        return text


def solve(model, new_captcha, attempts=5):
    """Calls new_captcha(), which returns a BGR image, until one can be read. None if all attempts fail."""
    for _ in range(attempts):
        text = model.predict(new_captcha())
        if text is not None:
            return text
    return None


if __name__ == "__main__":
    configs = BaseModelConfigs.load("model/configs.yaml")
    model = ImageToWordModel(os.path.join(configs.model_path, "model.onnx"), configs.vocab)
    folder = sys.argv[1] if len(sys.argv) > 1 else "dataset"
    files = [f for f in sorted(os.listdir(folder)) if f.endswith(".png")]
    wrong = rejected = 0
    for f in files:
        label, text = f[:-4], model.predict(cv2.imread(os.path.join(folder, f)))
        if text is None:
            rejected += 1
        elif text != label:
            wrong += 1
            print(f"{label} -> {text}")
    answered = len(files) - rejected
    print(f"new captcha requested: {rejected}/{len(files)} ({rejected / len(files):.2%})")
    if answered:
        print(f"correct among the {answered} answered: {(answered - wrong) / answered:.2%} ({wrong} wrong)")
