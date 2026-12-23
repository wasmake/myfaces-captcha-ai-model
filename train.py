"""Trains on dataset/ plus, if present, dataset-extra/. Pass other folders as arguments."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import tensorflow as tf
import tf2onnx

from configs import ModelConfigs
from model import build_core, straight_index, with_colour_input

VAL_DIR = os.environ.get("VAL_DIR", "dataset-val")
configs = ModelConfigs()
H, W, L = configs.height, configs.width, configs.max_text_length
STRAIGHT = straight_index(H, W)


def list_images(folder):
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".png")]


def text_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def load(paths, vocab):
    def read(path):
        image = cv2.imread(path)
        if image.shape[:2] != (H, W):
            image = cv2.resize(image, (W, H))
        return np.append(image.max(-1).reshape(-1), np.uint8(255))[STRAIGHT][..., None]
    x = np.empty((len(paths), H, W, 1), "uint8")
    with ThreadPoolExecutor() as pool:
        for i, image in enumerate(pool.map(read, paths)):
            x[i] = image
    # Shorter texts are padded with one extra class: len(vocab) means "no character".
    y = np.full((len(paths), L), len(vocab), "int32")
    for i, p in enumerate(paths):
        text = text_of(p)
        y[i, :len(text)] = [vocab.index(c) for c in text]
    return x, y


def exact(y_true, y_pred):
    hits = tf.equal(tf.cast(y_true, tf.int64), tf.argmax(y_pred, -1))
    return tf.reduce_mean(tf.cast(tf.reduce_all(hits, -1), tf.float32))


def jitter(x, y):
    """Shifts the image a few pixels and adds specks to the strokes, as some Java versions draw them."""
    x = tf.cast(x, tf.float32)
    specks = tf.random.uniform(tf.shape(x), 0, 60) * tf.cast(tf.random.uniform(tf.shape(x)) < 0.12, tf.float32)
    x = tf.where(x < 50, x + specks, x)
    x = tf.pad(x, [[0, 0], [3, 3], [4, 4], [0, 0]], mode="SYMMETRIC")
    top, left = tf.random.uniform([], 0, 7, tf.int32), tf.random.uniform([], 0, 9, tf.int32)
    return x[:, top:top + H, left:left + W], y


folders = sys.argv[1:] or [d for d in ("dataset", "dataset-extra") if os.path.isdir(d)]
train_paths = [p for d in folders for p in list_images(d)]
if os.path.isdir(VAL_DIR):
    val_paths = list_images(VAL_DIR)
else:
    np.random.default_rng(0).shuffle(train_paths)
    cut = len(train_paths) // 20
    val_paths, train_paths = train_paths[:cut], train_paths[cut:]

configs.vocab = "".join(sorted({c for p in train_paths + val_paths for c in text_of(p)}))
os.makedirs(configs.model_path, exist_ok=True)
configs.save()

x, y = load(train_paths, configs.vocab)
xv, yv = load(val_paths, configs.vocab)
print(f"train {x.shape} val {xv.shape} vocab {configs.vocab}", flush=True)

steps = len(x) // configs.batch_size


def batches():
    for _ in range(configs.train_epochs):
        order = np.random.permutation(len(x))
        for i in range(steps):
            idx = order[i * configs.batch_size:(i + 1) * configs.batch_size]
            yield x[idx], y[idx]


train = tf.data.Dataset.from_generator(
    batches,
    output_signature=(tf.TensorSpec((None, H, W, 1), tf.uint8), tf.TensorSpec((None, L), tf.int32)),
).map(jitter).prefetch(4)

core = build_core(H, W, L, len(configs.vocab) + 1)
if os.environ.get("INIT_MODEL"):  # fine-tune from an existing model.h5
    core.load_weights(os.environ["INIT_MODEL"])
core.summary()
core.compile(
    optimizer=tf.keras.optimizers.Adam(
        tf.keras.optimizers.schedules.CosineDecay(configs.learning_rate, steps * configs.train_epochs, alpha=0.01)),
    loss="sparse_categorical_crossentropy",
    metrics=[exact],
)
best = os.path.join(configs.model_path, "model.h5")
core.fit(
    train, steps_per_epoch=steps, epochs=configs.train_epochs,
    validation_data=(xv, yv), validation_batch_size=128, verbose=2,
    callbacks=[tf.keras.callbacks.ModelCheckpoint(best, monitor="val_loss", save_best_only=True, verbose=1)],
)

core.load_weights(best)
tf2onnx.convert.from_keras(with_colour_input(core, H, W), output_path=os.path.join(configs.model_path, "model.onnx"))
print("saved", os.path.join(configs.model_path, "model.onnx"))
