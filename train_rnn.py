"""各エピソードの (z_t, a_t) から z_{t+1} を学習する。"""
import numpy as np
import tensorflow as tf

from config import cfg, models, series
from mdn_rnn import make_rnn, negative_log_likelihood
from vae import sample


def batch(indices):
    shape = (len(indices), cfg.frames)
    mu = np.zeros((*shape, cfg.latent), np.float32)
    lv = np.zeros_like(mu)
    actions = np.zeros((*shape, 3), np.float32)
    mask = np.zeros((len(indices), cfg.frames - 1), bool)
    for row, i in enumerate(indices):
        with np.load(series / f"{i:05}.npz") as data:
            n = len(data["mu"])
            if not 2 <= n <= cfg.frames:
                raise ValueError(f"Invalid sequence length {n} in episode {i}")
            mu[row, :n], lv[row, :n] = data["mu"], data["lv"]
            actions[row, :n] = data["actions"]
            mask[row, :n-1] = True
    return mu, lv, actions, mask


def train():
    tf.keras.utils.set_random_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = make_rnn()
    optimizer = tf.keras.optimizers.Adam(cfg.rnn_lr, clipvalue=cfg.clip)

    @tf.function
    def step(mu, lv, actions, mask):
        z = sample(mu, lv)
        inputs = tf.concat([z[:, :-1], actions[:, :-1]], axis=-1)
        zeros = tf.zeros((tf.shape(mu)[0], cfg.units))
        with tf.GradientTape() as tape:
            params, _, _ = model([inputs, zeros, zeros], training=True)
            loss = negative_log_likelihood(params, z[:, 1:], mask)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    for epoch in range(cfg.rnn_epochs):
        indices = rng.permutation(cfg.episodes)
        metric = tf.keras.metrics.Mean()
        for start in range(0, cfg.episodes, cfg.rnn_batch):
            loss = step(*batch(indices[start:start + cfg.rnn_batch]))
            metric.update_state(loss)
        print(epoch + 1, float(metric.result()), flush=True)
        model.save_weights(models / "rnn.weights.h5")


if __name__ == "__main__":
    train()
