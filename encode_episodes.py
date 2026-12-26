"""VAE の平均と対数分散を保存し、RNN 学習時に再サンプリングする。"""
import numpy as np

from config import cfg, records, series
from vae import load_encoder


def encode():
    encoder = load_encoder()
    series.mkdir(parents=True, exist_ok=True)
    for i in range(cfg.episodes):
        name = f"{i:05}.npz"
        with np.load(records / name) as data:
            images = data["images"]
            batches = [encoder(images[j:j+cfg.vae_batch].astype("float32") / 255)
                       for j in range(0, len(images), cfg.vae_batch)]
            mu, lv = map(np.concatenate, zip(*batches))
            np.savez(series / name, mu=mu, lv=lv, actions=data["actions"])
        if i % 100 == 0:
            print(i, flush=True)


if __name__ == "__main__":
    encode()
