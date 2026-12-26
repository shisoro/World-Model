"""ランダム走行のみを記録する。画像 t の直後の操作が action[t]。"""
import gymnasium as gym
import numpy as np
from PIL import Image

from config import cfg, records


def preprocess(frame):
    return np.asarray(Image.fromarray(frame[:84]).resize((64, 64), Image.Resampling.BILINEAR))


def collect():
    records.mkdir(parents=True, exist_ok=True)
    env = gym.make(cfg.env)
    try:
        for i in range(cfg.episodes):
            path = records / f"{i:05}.npz"
            if path.exists():
                continue
            obs, _ = env.reset(seed=cfg.seed + i)
            env.action_space.seed(cfg.seed + i)
            images, actions = [], []
            for _ in range(cfg.frames):
                images.append(preprocess(obs))
                action = env.action_space.sample()
                actions.append(action)
                obs, _, done, truncated, _ = env.step(action)
                if done or truncated:
                    break
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, images=images, actions=actions)
            tmp.replace(path)
            print(i + 1, len(images), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    collect()
