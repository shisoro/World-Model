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

    cell = next(layer.cell for layer in rnn.layers if isinstance(layer, tf.keras.layers.LSTM))

    @tf.function
    def policy(images, h, c, weights, noise):
        mu, lv = encoder(tf.cast(images, tf.float32) / 255)
        z = mu + tf.exp(lv / 2) * noise
        features = tf.concat([z, h, tf.ones_like(z[:, :1])], axis=1)
        raw = tf.tanh(tf.matmul(features[:, None], weights)[:, 0])
        action = tf.stack([raw[:, 0], (raw[:, 1] + 1) / 2,
                           tf.maximum(raw[:, 2], 0.)], axis=1)
        # 1 ステップの状態更新だけを行い、混合分布の出力層は省く。
        _, (h, c) = cell(tf.concat([z, action], axis=1), [h, c])
        return action, h, c

    return policy


def rollout(env, policy, params, seed):
    obs, _ = env.reset(seed=int(seed))
    rng = np.random.default_rng(seed)
    weights = tf.constant(params.reshape(1, -1, 3), tf.float32)
    h = c = tf.zeros((1, cfg.units))
    total = 0.
    for _ in range(cfg.frames):
        noise = rng.standard_normal((1, cfg.latent), dtype=np.float32)
        action, h, c = policy(preprocess(obs)[None], h, c, weights, noise)
        obs, reward, done, truncated, _ = env.step(action.numpy()[0])
        total += reward
        if done or truncated:
            break
    return total


def batch_scores(envs, policy, candidates, seeds):
    """候補とコースの全組み合わせを固定サイズのバッチで評価する。"""
    n = envs.num_envs
    params = np.asarray(candidates, dtype=np.float32).reshape(len(candidates), -1, 3)
    totals = np.zeros(len(candidates) * len(seeds))
    for start in range(0, len(totals), n):
        # 端数は最後の走行で埋め、集計から除外する。
        size = min(n, len(totals) - start)
        indices = start + np.minimum(np.arange(n), size - 1)
        rows, cols = np.divmod(indices, len(seeds))
        courses = [int(seeds[i]) for i in cols]
        images, _ = envs.reset(seed=courses)
        weights = tf.constant(params[rows])
        h = c = tf.zeros((n, cfg.units))
        noise = np.stack([
            np.random.default_rng(seed).standard_normal(
                (cfg.frames, cfg.latent), dtype=np.float32)
            for seed in courses
        ], axis=1)
        active = np.ones(n, dtype=bool)
        rewards = np.zeros(n)
        for sample in noise:
            actions, h, c = policy(images, h, c, weights, sample)
            images, reward, done, truncated, _ = envs.step(actions.numpy())
            # 自動リセット後の報酬は含めない。
            rewards[active] += reward[active]
            active &= ~(done | truncated)
            if not active.any():
                break
        totals[start:start + size] = rewards[:size]
    return totals.reshape(len(candidates), len(seeds)).mean(axis=1)
