#!/usr/bin/env python3
"""Audit whether confirmation generation and candidate replay share a prefix."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")

import numpy as np

from paths import RUN_ROOT, ensure_dir, guarded_write, write_json

import replay_candidate_pools as replay


OUTPUT = RUN_ROOT / "prefix_determinism_audit_v1"
MANIFEST = (
    RUN_ROOT
    / "parents_v8/parent_manifest_v8_scored_confirmation.json"
)
REPLAY_ROOT = RUN_ROOT / "candidate_replay_v3/confirmation"


def max_abs(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def write_csv(path, rows):
    with guarded_write(path, "create").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    ensure_dir(OUTPUT)
    parents = json.loads(MANIFEST.read_text(encoding="utf-8"))["parents"]
    parents = [row for row in parents if row["split"] == "confirmation"]
    direct = {
        (int(row["task_id"]), int(row["episode_id"])): row
        for row in (
            json.loads(line)
            for line in (
                RUN_ROOT / "direct_bank_v2/episodes.jsonl"
            ).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    env = replay.get_env()
    visual_env = replay.get_visual_env()
    rows = []
    for parent in parents:
        parent_key = parent["parent_key"]
        actions = np.asarray(
            direct[(parent["task_id"], parent["episode_id"])]["actions"],
            dtype=np.float32,
        )
        with np.load(
            REPLAY_ROOT / (parent_key + ".npz"),
            allow_pickle=False,
        ) as stored:
            expected_pixels = np.asarray(
                stored["prefix_image"], dtype=np.uint8
            )
            expected_state = np.asarray(
                stored["prefix_state"], dtype=np.float32
            )
            expected_qpos = np.asarray(
                stored["prefix_qpos"], dtype=np.float64
            )
            expected_qvel = np.asarray(
                stored["prefix_qvel"], dtype=np.float64
            )
            expected_target = np.asarray(
                stored["prefix_target"], dtype=np.float64
            )
        repeat_errors = []
        for repeat_index in range(args.repeats):
            _, info, _ = replay.reset_and_prefix(
                env, parent, actions
            )
            pixels, _ = replay.copy_state_and_render(
                env, visual_env
            )
            current_state = replay.state_37d(env)
            current_qpos = np.asarray(
                env.unwrapped._data.qpos, dtype=np.float64
            ).copy()
            current_qvel = np.asarray(
                env.unwrapped._data.qvel, dtype=np.float64
            ).copy()
            current_target = np.asarray(
                env.unwrapped._data.mocap_pos, dtype=np.float64
            ).copy()
            row = {
                "parent_key": parent_key,
                "repeat_index": repeat_index,
                "state_37d_max_abs_diff": max_abs(
                    current_state, expected_state
                ),
                "qpos_max_abs_diff": max_abs(
                    current_qpos, expected_qpos
                ),
                "qvel_max_abs_diff": max_abs(
                    current_qvel, expected_qvel
                ),
                "target_max_abs_diff": max_abs(
                    current_target, expected_target
                ),
                "pixel_max_abs_diff": int(
                    np.max(
                        np.abs(
                            pixels.astype(np.int16)
                            - expected_pixels.astype(np.int16)
                        )
                    )
                ),
                "pixel_changed_fraction": float(
                    np.mean(pixels != expected_pixels)
                ),
            }
            row["exact_1e_6"] = bool(
                row["state_37d_max_abs_diff"] <= 1e-6
                and row["qpos_max_abs_diff"] <= 1e-6
                and row["qvel_max_abs_diff"] <= 1e-6
                and row["target_max_abs_diff"] <= 1e-6
                and row["pixel_max_abs_diff"] == 0
            )
            rows.append(row)
            repeat_errors.append(row)
        print(
            json.dumps(
                {
                    "parent_key": parent_key,
                    "repeat_exact": sum(
                        row["exact_1e_6"] for row in repeat_errors
                    ),
                    "max_state_error": max(
                        row["state_37d_max_abs_diff"]
                        for row in repeat_errors
                    ),
                    "max_pixel_diff": max(
                        row["pixel_max_abs_diff"]
                        for row in repeat_errors
                    ),
                }
            ),
            flush=True,
        )
    write_csv(OUTPUT / "per_repeat.csv", rows)
    summary_rows = []
    for parent_key in sorted({row["parent_key"] for row in rows}):
        selected = [
            row for row in rows if row["parent_key"] == parent_key
        ]
        summary_rows.append(
            {
                "parent_key": parent_key,
                "repeats": len(selected),
                "exact_repeats": sum(
                    row["exact_1e_6"] for row in selected
                ),
                "max_state_error": max(
                    row["state_37d_max_abs_diff"] for row in selected
                ),
                "max_qpos_error": max(
                    row["qpos_max_abs_diff"] for row in selected
                ),
                "max_qvel_error": max(
                    row["qvel_max_abs_diff"] for row in selected
                ),
                "max_pixel_diff": max(
                    row["pixel_max_abs_diff"] for row in selected
                ),
                "max_pixel_changed_fraction": max(
                    row["pixel_changed_fraction"] for row in selected
                ),
                "all_repeats_exact": bool(
                    all(row["exact_1e_6"] for row in selected)
                ),
            }
        )
    write_csv(OUTPUT / "per_parent.csv", summary_rows)
    summary = {
        "status": "completed",
        "parents": len(summary_rows),
        "repeats_per_parent": args.repeats,
        "all_parents_all_repeats_exact": all(
            row["all_repeats_exact"] for row in summary_rows
        ),
        "parents_all_exact": sum(
            row["all_repeats_exact"] for row in summary_rows
        ),
        "parents_with_tolerance_failure": sum(
            not row["all_repeats_exact"] for row in summary_rows
        ),
        "max_state_error": max(
            row["max_state_error"] for row in summary_rows
        ),
        "max_qpos_error": max(
            row["max_qpos_error"] for row in summary_rows
        ),
        "max_qvel_error": max(
            row["max_qvel_error"] for row in summary_rows
        ),
        "max_pixel_diff": max(
            row["max_pixel_diff"] for row in summary_rows
        ),
        "max_pixel_changed_fraction": max(
            row["max_pixel_changed_fraction"]
            for row in summary_rows
        ),
        "per_parent": summary_rows,
    }
    write_json(OUTPUT / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_parent"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
