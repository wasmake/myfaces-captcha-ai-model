import tensorflow as tf
from keras import layers
from keras.models import Model


def ink(images):
    """Text is pure black, so the brightest channel separates it from any background colour."""
    return tf.reduce_max(images, axis=-1, keepdims=True)


def build_core(height, width, text_length, vocab_size, dropout=0.3):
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
    x = layers.Dense(384, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(text_length * vocab_size)(x)
    x = layers.Reshape((text_length, vocab_size))(x)
    return Model(inputs, layers.Softmax(name="output")(x))


def with_colour_input(core, height, width):
    """Wraps the core so the exported model takes plain BGR images."""
    inputs = layers.Input((height, width, 3), name="input")
    return Model(inputs, core(layers.Lambda(ink)(inputs)))
