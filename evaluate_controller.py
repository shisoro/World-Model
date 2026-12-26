"""学習・検証から独立したコースで累積報酬を集計する。"""
import gymnasium as gym
import numpy as np

from config import cfg, models
from controller import load_policy, rollout


def evaluate():
    policy = load_policy()
    params = np.load(models / "controller.npy")
    env = gym.make(cfg.env)
    try:
        scores = [rollout(env, policy, params, 200_000 + i) for i in range(cfg.tests)]
        print(f"n={len(scores)} mean={np.mean(scores):.3f} std={np.std(scores):.3f}")
    finally:
        env.close()


if __name__ == "__main__":
    evaluate()
