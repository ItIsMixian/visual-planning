#!/usr/bin/env bash
# Train the Cube DINO-WM predictor from the released checkpoint, with a frozen or a trainable encoder.
#   train_cube_encoder.sh RUN_DIR false            frozen encoder (A0)
#   train_cube_encoder.sh RUN_DIR true 1e-7        fine-tuned encoder (A1)
# Further arguments go to the upstream Hydra config.
# Required environment: POINT_LEWM (checkout), WARM_START (model_latest.pth),
# SWM_H5_DIR (directory of cube_single_expert.h5), TORCH_HOME.
set -euo pipefail

run_dir=$1
train_encoder=$2
encoder_lr=${3:-1e-6}  # unused when the encoder is frozen
shift $(($# < 3 ? $# : 3))

test ! -e "$run_dir"
mkdir -p "$run_dir/checkpoints"
run_dir=$(realpath "$run_dir")
scripts=$(dirname "$(realpath "$0")")
cp "$WARM_START" "$run_dir/checkpoints/model_latest.pth"  # upstream resumes from this file

cd "$POINT_LEWM"
python "$scripts/train_dinowm_swm.py" env=swm_cube run_dir="$run_dir" training.epochs=3 training.seed=0 \
  model.train_encoder="$train_encoder" training.encoder_lr="$encoder_lr" "$@" 2>&1 | tee "$run_dir/train.log"
