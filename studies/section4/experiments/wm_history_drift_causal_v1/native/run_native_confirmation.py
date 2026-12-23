"""Run the Native history diagnostic on the frozen new-window confirmation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

THIS = Path(__file__).resolve()
EXPERIMENT_ROOT = THIS.parents[1]
sys.path.insert(0, str(EXPERIMENT_ROOT))
sys.path.insert(0, str(THIS.parent))

from common import REPORT_ROOT, RUN_ROOT, ensure_dir, guard_read, guard_write
from native_model import image_transform, load_model
from run_native_history_diagnostics import run_context


def add_seed(path, planner_seed):
    frame = pd.read_csv(path)
    frame.insert(0, "planner_seed", planner_seed)
    frame.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner-seed", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    manifest = json.loads(
        guard_read(REPORT_ROOT / "confirm_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    scenes = manifest["scenes"]
    end = len(scenes) if args.end is None else min(args.end, len(scenes))
    run_dir = ensure_dir(
        RUN_ROOT / "agent_b" / f"confirm_seed{args.planner_seed}_v1"
    )
    output_dir = ensure_dir(run_dir / "contexts")
    physics_dir = (
        RUN_ROOT
        / "shared/confirm_physics_v3"
        / f"seed{args.planner_seed}"
    )
    model = load_model(torch.device("cuda"))
    image_tf = image_transform()
    for index in range(args.start, end):
        condition_path = output_dir / f"context_{index:03d}_conditions.csv"
        time_path = output_dir / f"context_{index:03d}_time.csv"
        if condition_path.exists() and time_path.exists():
            continue
        summary = run_context(
            model,
            index,
            scenes[index],
            physics_dir,
            output_dir,
            image_tf,
        )
        add_seed(condition_path, args.planner_seed)
        add_seed(time_path, args.planner_seed)
        print(json.dumps(summary), flush=True)
    conditions = sorted(output_dir.glob("context_*_conditions.csv"))
    times = sorted(output_dir.glob("context_*_time.csv"))
    if len(conditions) == len(scenes):
        pd.concat(
            [pd.read_csv(path) for path in conditions], ignore_index=True
        ).to_csv(
            guard_write(run_dir / "historical_interventions.csv"),
            index=False,
        )
        pd.concat(
            [pd.read_csv(path) for path in times], ignore_index=True
        ).to_csv(
            guard_write(run_dir / "time_resolved_errors.csv"),
            index=False,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
