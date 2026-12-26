#!/bin/sh
set -eu
cd "$(dirname "$0")"
export WM_SMOKE=1
. ./gpu_env.sh
uv run --locked python -c "import tensorflow as tf; devices=tf.config.list_physical_devices('GPU'); assert devices, 'TensorFlow GPU was not detected'; print('GPU:', ', '.join(device.name for device in devices))"
for stage in collect_random train_vae encode_episodes train_rnn train_controller evaluate_controller
do
    echo "$stage"
    uv run --locked "$stage.py"
done
