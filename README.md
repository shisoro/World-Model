# World Models — CarRacing

TensorFlow と Gymnasium の CarRacing-v3 を使用する。VAE の学習データはランダム走行のみ。Controller の走行中は VAE と RNN を固定し、走行結果を画像データに追加しない。

## セットアップと動作確認

Python 3.12 と uv を使用する。

```sh
cd /home/amou/Research
uv sync --locked
. ./gpu_env.sh
uv run --locked python -c "import tensorflow as tf; devices=tf.config.list_physical_devices('GPU'); assert devices, 'TensorFlow GPU was not detected'; print('GPU:', ', '.join(device.name for device in devices))"
sh smoke_test.sh
```

短縮テストは 2 走行 × 8 フレーム、CMA-ES は 4 個体 × 1 世代。出力先は smoke/ に限定する。報酬は性能評価に使えない。

## 本番実行

以下を順に実行する。全工程の設定は config.py にある。

```sh
uv run collect_random.py       # ランダム操作と画像を data/random/ に保存
uv run train_vae.py            # 画像を圧縮・復元する VAE を学習
uv run encode_episodes.py      # 平均・対数分散・操作を data/encoded/ に保存
uv run train_rnn.py            # 次時刻の潜在変数の条件付き分布を学習
uv run train_controller.py     # CMA-ES で操作を決める線形層を探索
uv run evaluate_controller.py  # 独立した 100 コースで平均報酬と標準偏差を表示
```

[著者の収集手順](https://github.com/hardmaru/WorldModelsExperiments/tree/master/carracing) に合わせ、ランダム走行を複数プロセスで収集する。config.py の collect_workers で並列数を指定する（既定は論理 CPU 数と 8 の小さい方、1 で逐次実行）。保存完了順にファイル名とフレーム数を表示する。シードは走行番号で決まり、並列数には依存しない。

モデル定義は vae.py、mdn_rnn.py、controller.py に分けた。重みは models/ に保存する。latest.npy は直近世代の首位、controller.npy は検証平均が最高の個体。収集済みの同名ファイルは再利用する。収集条件を変える場合は data/ と models/ を退避する。学習は毎回初期化するため、再学習した段階以降は順に再実行する。

## 設定の根拠

- [原著の Car Racing と付録](https://worldmodels.github.io/) に合わせ、ランダム走行 10,000 回、VAE は潜在 32 次元で 1 エポック、MDN-RNN は LSTM 256 ユニット・混合数 5 で 20 エポック。Controller は z と h を使い、バイアス込みで 867 パラメータ。64 個体を各 16 回評価し、25 世代ごとに 1,024 回検証する。論文での到達時点を参考に 1,800 世代で終了する。
- 著者の [VAE](https://github.com/hardmaru/WorldModelsExperiments/blob/master/carracing/vae_train.py)、[RNN](https://github.com/hardmaru/WorldModelsExperiments/blob/master/carracing/rnn_train.py)、[CMA-ES](https://github.com/hardmaru/WorldModelsExperiments/blob/master/carracing/train.py) から、バッチ各 100、学習率 0.0001 と 0.001、KL 下限係数 0.5、勾配クリップ 1、初期標準偏差 0.1 を補った。公開コードの 10 エポックと 4,000 更新より論文の学習回数を優先した。
- 本実装では上部 84 行を 64×64 に縮小する。最大 1,000 フレームから 999 遷移を作り、短い走行のパディングは損失から除く。乱数の初期値は 42。旧 Gym の v0 とは環境や前処理が異なり、同じ報酬や最適性は保証されない。

最大 1,000 万枚の画像は圧縮前で約 123 GB。潜在分布だけでも約 2.6 GB を使う。Controller の学習は検証を除いても約 184 万走行になる。config.py の controller_workers（既定は最大 16）で同時走行数を指定する。各プロセスで環境と画像前処理を実行し、親プロセスで VAE と LSTM の推論をまとめて行う。並列数や実行デバイスにより浮動小数点の丸め誤差で走行結果が変わる場合がある。まず短縮テストを推奨する。

## Git

初回 push 後は git pull --ff-only で変更を取り込み、変更をコミットして git push で同期する。仮想環境、走行データ、重み、短縮テストの出力は同期対象外。
