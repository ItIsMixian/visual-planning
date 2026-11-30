#!/bin/bash
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=72G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --export=ALL
set -euo pipefail
: "${RUN_OUTPUT:?set a fresh absolute output path}" "${STABLEWM_HOME:?set the dataset directory}" "${TRAIN_PYTHON:?set the Python executable}" "${ROLLOUT_MODE:?noise or rollout}" "${PREFLIGHT_DIR:?set preflight receipt directory}"
src="$SLURM_SUBMIT_DIR/experiments/pusht_rollout"
launcher=/share/apps/pytorch/2.9.1/run-pytorch.bash
test ! -e "$RUN_OUTPUT"
test -r "$STABLEWM_HOME/pusht_expert_train.h5"
sigma=$(python3 - "$PREFLIGHT_DIR" <<'PYCODE'
import json, math, sys
from pathlib import Path
p=Path(sys.argv[1])
for mode in ("teacher","noise","rollout"):
    assert json.loads((p/f"cpu-{mode}.json").read_text())["steps"] == 200
n=json.loads((p/"noise.json").read_text())
assert n["n_windows"] == 198172 and math.isfinite(n["sigma"]) and n["sigma"] > 0
print(n["sigma"])
PYCODE
)
case "$ROLLOUT_MODE" in noise) window=4;; rollout) window=8;; *) exit 2;; esac
: "${WANDB_ENTITY:?set your W&B entity}"
exec "$launcher" "$TRAIN_PYTHON" "$src/train.py" "rollout_mode=$ROLLOUT_MODE" "noise_sigma=$sigma" "data.dataset.num_steps=$window" trainer.devices=1 trainer.max_steps=200 wandb.enabled=true "wandb.config.entity=$WANDB_ENTITY" "wandb.config.id=pusht-$ROLLOUT_MODE-$SLURM_JOB_ID" "wandb.config.name=PushT-$ROLLOUT_MODE-200steps"
