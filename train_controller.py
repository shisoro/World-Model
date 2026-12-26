"""CMA-ES で線形層だけを最適化し、検証平均が最高の重みを保存する。"""
import cma
import gymnasium as gym
import numpy as np

from config import cfg, models
from controller import PARAMETERS, load_policy, rollout


def train():
    policy = load_policy()
    rng = np.random.default_rng(cfg.seed)
    search = cma.CMAEvolutionStrategy(np.zeros(PARAMETERS), cfg.sigma, {
        "popsize": cfg.population, "seed": cfg.seed, "verbose": -9})
    best = -np.inf
    env = gym.make(cfg.env)

    def score(params, seeds):
        return np.mean([rollout(env, policy, params, seed) for seed in seeds])

    try:
        for generation in range(1, cfg.generations + 1):
            candidates = search.ask()
            seeds = rng.integers(1_000_000, 2**31, size=cfg.trials)
            scores = np.array([score(p, seeds) for p in candidates])
            search.tell(candidates, -scores)
            winner = candidates[scores.argmax()]
            print(generation, "mean", scores.mean(), "max", scores.max(), flush=True)
            np.save(models / "latest.npy", winner)
            if generation % cfg.check_every == 0 or generation == cfg.generations:
                validation = score(winner, range(100_000, 100_000 + cfg.validation))
                print("validation", validation, flush=True)
                if validation > best:
                    best = validation
                    np.save(models / "controller.npy", winner)
    finally:
        env.close()


if __name__ == "__main__":
    train()
