"""ランダム走行のみを記録する。画像 t の直後の操作が action[t]。"""
import gymnasium as gym
import numpy as np
from PIL import Image

from config import cfg, records

# 環境画像(96,96,3)
# → (84,96,3):上部84行だけ切り出す
# → (64,64,3):64×64へリサイズ（基準を統一させるため）
# → 64×64×RGBの数値配列:NumPy配列へ変換
def preprocess(frame):
    return np.asarray(
        Image.fromarray(frame[:84])
        .resize((64, 64), Image.Resampling.BILINEAR)
        )


def collect():
    records.mkdir(parents=True, exist_ok=True)
    env = gym.make(cfg.env)
    try:
        for i in range(cfg.episodes):
            path = records / f"{i:05}.npz"
            if path.exists():
                continue
            obs, _ = env.reset(seed=cfg.seed + i)   # エピソードごとにランダムシード　obs:観測, _:情報辞書
            env.action_space.seed(cfg.seed + i)     # 行動空間の乱数をランダムシードで初期化
            images, actions = [], []
            for _ in range(cfg.frames):             # cfg.frames:1エピソードに使用するフレーム数
                images.append(preprocess(obs))
                action = env.action_space.sample()  # 環境が許容する空間からランダムな行動を生成
                actions.append(action)
                # 画像(96,96,3), 画素値:0〜255, 0:黒, 255: 最大の色強度, チャンネル(赤,緑,青)                
                obs, _, done, truncated, _ = env.step(action)   
                if done or truncated:   # タスク終了または時間制限による打ち切りでエピソード終了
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
