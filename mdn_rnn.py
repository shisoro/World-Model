"""LSTM と潜在次元ごとの混合ガウス分布で次の z を予測する。"""
import math

import tensorflow as tf

from config import cfg


def make_rnn():
    inputs = tf.keras.Input((None, cfg.latent + 3))
    h, c = [tf.keras.Input((cfg.units,)) for _ in range(2)]
    lstm = tf.keras.layers.LSTM(cfg.units, return_sequences=True, return_state=True)
    sequence, next_h, next_c = lstm(inputs, initial_state=[h, c])
    params = tf.keras.layers.Dense(cfg.latent * cfg.mixtures * 3)(sequence)
    return tf.keras.Model([inputs, h, c], [params, next_h, next_c])


def negative_log_likelihood(params, target, mask):
    shape = [tf.shape(target)[0], -1, cfg.latent, 3 * cfg.mixtures]
    logits, mean, log_std = tf.split(tf.reshape(params, shape), 3, axis=-1)
    log_std = tf.clip_by_value(log_std, -10., 10.)
    delta = (target[..., None] - mean) * tf.exp(-log_std)
    log_pdf = -0.5 * (tf.square(delta) + math.log(2 * math.pi)) - log_std
    log_prob = tf.reduce_logsumexp(tf.nn.log_softmax(logits) + log_pdf, axis=-1)
    return -tf.reduce_mean(tf.boolean_mask(log_prob, mask))
