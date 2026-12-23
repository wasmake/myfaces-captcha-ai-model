import numpy as np
import tensorflow as tf
from keras import layers
from keras.models import Model


# The library always distorts the text the same way: it moves each column by COLUMN_SHIFT pixels down
# and then each row by ROW_SHIFT pixels to the right. Undoing it leaves the letters straight.
ROW_SHIFT = [
    0, 1, 1, 0, 0, 0, 0, -1, -1, -2, -2, -3, -3, -4, -4, -5, -5, -5, -6, -6, -7, -7, -7, -8, -8, -8, -8, -9,
    -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -8, -8, -8, -8, -7, -7, -7, -6, -6,
    -6, -5, -5, -4, -4, -3, -3, -2, -2, -1, -1, -1, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
]
COLUMN_SHIFT = [
    0, 1, 1, 0, 0, 0, 0, -1, -1, -2, -2, -3, -3, -4, -4, -5, -5, -5, -6, -6, -7, -7, -7, -8, -8, -8, -8, -9,
    -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -8, -8, -8, -8, -7, -7, -7, -6, -6,
    -6, -5, -5, -4, -4, -3, -3, -2, -2, -1, -1, -1, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 6, 7, 7,
    7, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7, 6, 6, 5, 5, 5,
    4, 4, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, -1, -1, -2, -2, -3, -3, -3, -4, -4, -5, -5, -6, -6, -6, -7, -7, -7,
    -8, -8, -8, -8, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -8, -8, -8, -8,
    -7, -7, -7, -6, -6, -5, -5, -5, -4, -4, -3, -3, -2, -2, -1, -1, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5,
    5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 7, 7, 7,
    7, 6, 6, 5, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, -1, -1, -2, -2, -3, -3, -4, -4, -5, -5, -5, -6, -6,
    -6, -7, -7, -7, -8, -8, -8, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9,
]


def straight_index(height, width):
    """For every pixel of the straight image, its position in the flattened original (height * width = outside)."""
    y, x = np.mgrid[:height, :width]
    y = y + np.array(COLUMN_SHIFT)[x]
    inside = (y >= 0) & (y < height)
    x = x + np.array(ROW_SHIFT)[y.clip(0, height - 1)]
    inside &= (x >= 0) & (x < width)
    return np.where(inside, y * width + x, height * width).astype("int32")


def ink(images):
    """Text is pure black, so the brightest channel separates it from any background colour."""
    return tf.reduce_max(images, axis=-1, keepdims=True)


def build_core(height, width, text_length, classes, dropout=0.3):
    """Predicts every character position on its own, so repeated letters cannot collapse as in CTC."""
    def conv(x, filters, strides=1):
        x = layers.Conv2D(filters, 3, strides=strides, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        return layers.ReLU()(x)

    inputs = layers.Input((height, width, 1))
    x = layers.Rescaling(1 / 255)(inputs)
    x = conv(x, 24, strides=2)
    x = conv(x, 32)
    x = layers.MaxPooling2D(2)(x)
    x = conv(x, 64)
    x = conv(x, 64)
    x = layers.MaxPooling2D(2)(x)
    x = conv(x, 128)
    x = conv(x, 128)
    x = layers.MaxPooling2D(2)(x)
    x = conv(x, 160)
    x = layers.Flatten()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(512, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(text_length * classes)(x)
    x = layers.Reshape((text_length, classes))(x)
    return Model(inputs, layers.Softmax(name="output")(x))


def with_colour_input(core, height, width):
    """Wraps the core so the exported model takes plain BGR images."""
    index = straight_index(height, width).reshape(-1)

    def prepare(images):
        flat = tf.reshape(ink(images), (-1, height * width))
        flat = tf.pad(flat, [[0, 0], [0, 1]], constant_values=255.0)
        return tf.reshape(tf.gather(flat, index, axis=1), (-1, height, width, 1))

    inputs = layers.Input((height, width, 3), name="input")
    return Model(inputs, core(layers.Lambda(prepare)(inputs)))
