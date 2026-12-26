"""ランダム走行画像から VAE を学習する。"""
import numpy as np
import tensorflow as tf

from config import cfg, models, records
from vae import make_vae, sample


def images():
    for i in range(cfg.episodes):
        with np.load(records / f"{i:05}.npz") as data:
            yield from data["images"]


def train():
    tf.keras.utils.set_random_seed(cfg.seed)
    encoder, decoder = make_vae()
    optimizer = tf.keras.optimizers.Adam(cfg.vae_lr)
    variables = encoder.trainable_variables + decoder.trainable_variables

    @tf.function
    def step(batch):
        x = tf.cast(batch, tf.float32) / 255
        with tf.GradientTape() as tape:
            mu, lv = encoder(x)
            reconstruction = decoder(sample(mu, lv))
            error = tf.reduce_sum(tf.square(x - reconstruction), axis=(1, 2, 3))
            kl = 0.5 * tf.reduce_sum(tf.square(mu) + tf.exp(lv) - lv - 1, axis=-1)
            loss = tf.reduce_mean(error + tf.maximum(kl, cfg.kl_tolerance * cfg.latent))
        optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss

    dataset = tf.data.Dataset.from_generator(
        images, output_signature=tf.TensorSpec((64, 64, 3), tf.uint8))
    batches = dataset.shuffle(10000).batch(cfg.vae_batch).prefetch(2)
    models.mkdir(parents=True, exist_ok=True)
    for epoch in range(cfg.epochs):
        metric = tf.keras.metrics.Mean()
        for i, batch in enumerate(batches):
            metric.update_state(step(batch))
            if i % 1000 == 0:
                print(epoch + 1, i, float(metric.result()), flush=True)
        encoder.save_weights(models / "encoder.weights.h5")
        decoder.save_weights(models / "decoder.weights.h5")


if __name__ == "__main__":
    train()
