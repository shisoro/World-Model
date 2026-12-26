"""凍結した VAE と LSTM を用いて線形 Controller を実環境で評価する。"""
import numpy as np
import tensorflow as tf

from collect_random import preprocess
from config import cfg, models
from mdn_rnn import make_rnn
from vae import load_encoder

PARAMETERS = (cfg.latent + cfg.units + 1) * 3


def load_policy():
    encoder = load_encoder()
    rnn = make_rnn()
    rnn.load_weights(models / "rnn.weights.h5")

    @tf.function
    def policy(image, h, c, weights, noise):
        mu, lv = encoder(tf.cast(image[None], tf.float32) / 255)
        z = mu + tf.exp(lv / 2) * noise
        features = tf.concat([z, h, tf.ones((1, 1))], axis=1)
        raw = tf.tanh(features @ weights)[0]
        action = tf.stack([raw[0], (raw[1] + 1) / 2, tf.maximum(raw[2], 0.)])
        inputs = tf.concat([z, action[None]], axis=1)
        _, h, c = rnn([inputs[:, None], h, c])
        return action, h, c

    return policy


def rollout(env, policy, params, seed):
    obs, _ = env.reset(seed=int(seed))
    rng = np.random.default_rng(seed)
    weights = tf.constant(params.reshape(-1, 3), tf.float32)
    h = c = tf.zeros((1, cfg.units))
    total = 0.
    for _ in range(cfg.frames):
        noise = rng.standard_normal((1, cfg.latent), dtype=np.float32)
        action, h, c = policy(preprocess(obs), h, c, weights, noise)
        obs, reward, done, truncated, _ = env.step(action.numpy())
        total += reward
        if done or truncated:
            break
    return total
