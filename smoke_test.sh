#!/bin/sh
set -eu
cd "$(dirname "$0")"
export WM_SMOKE=1
for stage in collect_random train_vae encode_episodes train_rnn train_controller evaluate_controller
do
    echo "$stage"
    uv run --locked "$stage.py"
done
