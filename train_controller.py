"""CMA-ES で線形層だけを最適化し、検証平均が最高の重みを保存する。"""
import gymnasium as gym
import numpy as np

from collect_random import preprocess
from config import cfg, models


class RacingImages(gym.ObservationWrapper):
    def __init__(self):
        super().__init__(gym.make(cfg.env))
        self.observation_space = gym.spaces.Box(0, 255, (64, 64, 3), np.uint8)

    def observation(self, observation):
        return preprocess(observation)


def train():
    # spawn した環境プロセスには TensorFlow を読み込ませない。
    import cma
    from controller import PARAMETERS, batch_scores, load_policy

    policy = load_policy()
    rng = np.random.default_rng(cfg.seed)
    search = cma.CMAEvolutionStrategy(np.zeros(PARAMETERS), cfg.sigma, {
        "popsize": cfg.population, "seed": cfg.seed, "verbose": -9})
    best = -np.inf
    workers = min(cfg.controller_workers, cfg.population * cfg.trials)
    envs = gym.vector.AsyncVectorEnv([RacingImages] * workers, context="spawn", copy=False)

    try:
        for generation in range(1, cfg.generations + 1):
            candidates = search.ask()
            seeds = rng.integers(1_000_000, 2**31, size=cfg.trials)
            scores = batch_scores(envs, policy, candidates, seeds)
            search.tell(candidates, -scores)
            winner = candidates[scores.argmax()]
            print(generation, "mean", scores.mean(), "max", scores.max(), flush=True)
            np.save(models / "latest.npy", winner)
            if generation % cfg.check_every == 0 or generation == cfg.generations:
                validation = batch_scores(
                    envs, policy, [winner], range(100_000, 100_000 + cfg.validation))[0]
                print("validation", validation, flush=True)
                if validation > best:
                    best = validation
                    np.save(models / "controller.npy", winner)
    finally:
        envs.close()


if __name__ == "__main__":
    train()
