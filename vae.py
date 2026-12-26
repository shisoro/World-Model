"""64×64 RGB 画像の畳み込み変分オートエンコーダ。"""
import tensorflow as tf
from tensorflow.keras import layers as L

from config import cfg, models


def make_vae():
    image = L.Input((64, 64, 3))
    x = image
    for width in (32, 64, 128, 256):
        x = L.Conv2D(width, 4, strides=2, activation="relu")(x)
    x = L.Flatten()(x)
    encoder = tf.keras.Model(image, [L.Dense(cfg.latent)(x), L.Dense(cfg.latent)(x)])
    decoder = tf.keras.Sequential([
        L.Input((cfg.latent,)), L.Dense(1024), L.Reshape((1, 1, 1024)),
        L.Conv2DTranspose(128, 5, strides=2, activation="relu"),
        L.Conv2DTranspose(64, 5, strides=2, activation="relu"),
        L.Conv2DTranspose(32, 6, strides=2, activation="relu"),
        L.Conv2DTranspose(3, 6, strides=2, activation="sigmoid"),
    ])
    return encoder, decoder


def load_encoder():
    encoder, _ = make_vae()
    encoder.load_weights(models / "encoder.weights.h5")
    return encoder


def sample(mu, logvar):
    return mu + tf.exp(0.5 * logvar) * tf.random.normal(tf.shape(mu))
