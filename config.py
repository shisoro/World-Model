"""CarRacing の実験設定。出典と変更点は README.md を参照。"""
import os
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Config:
    env: str = "CarRacing-v3"
    seed: int = 42
    episodes: int = 10_000
    collect_workers: int = min(16, os.cpu_count() or 1)
    frames: int = 1000
    latent: int = 32
    vae_batch: int = 100
    vae_lr: float = 1e-4
    kl_tolerance: float = 0.5
    epochs: int = 1
    units: int = 256
    mixtures: int = 5
    rnn_batch: int = 100
    rnn_lr: float = 1e-3
    clip: float = 1.0
    rnn_epochs: int = 20
    controller_workers: int = min(16, os.cpu_count() or 1)
    population: int = 64
    trials: int = 16
    sigma: float = 0.1
    generations: int = 100  # original 1800
    check_every: int = 25
    validation: int = 1024
    tests: int = 100


cfg = Config()
root = Path(__file__).resolve().parent
if os.getenv("WM_SMOKE") == "1":
    root /= "smoke"
    cfg = replace(cfg, episodes=2, frames=8, vae_batch=4, epochs=1,
                  rnn_batch=2, rnn_epochs=1, population=4, trials=1,
                  generations=1, check_every=1, validation=1, tests=1)

records = root / "data/random"
series = root / "data/encoded"
models = root / "models"
