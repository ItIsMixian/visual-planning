#!/usr/bin/env python3
"""Validate replayable direct successes and freeze parent cohorts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np
from PIL import Image

from paths import (
    OGBENCH_VENDOR,
    RUN_ROOT,
    ensure_dir,
    guarded_write,
    sha256,
    write_json,
)


sys.path.insert(0, str(OGBENCH_VENDOR))
import ogbench  # noqa: F401,E402


MAX_DEV = 64
MAX_CONFIRM = 32


def cache_action_space(env):
    cls = env.unwrapped.__class__
    if getattr(cls, "_c_line_parent_cached", False):
        return env
    original = cls.action_space

    def cached(self):
        if not hasattr(self, "_c_line_parent_box"):
            self._c_line_parent_box = original.fget(self)
        return self._c_line_parent_box

    cls.action_space = property(cached)
    cls._c_line_parent_cached = True
    return env


def state_37d(env) -> np.ndarray:
    old = env.unwrapped._ob_type
    env.unwrapped._ob_type = "states"
    try:
        return np.asarray(
            env.unwrapped.compute_observation(), dtype=np.float32
        ).copy()
    finally:
        env.unwrapped._ob_type = old


def reset_visual(env, row: dict):
    seed = int(row["reset_seed"])
    env.action_space.seed(seed)
    observation, info = env.reset(
        seed=seed,
        options={"task_id": int(row["task_id"]), "render_goal": False},
    )
    qpos_error = float(
        np.max(
            np.abs(
                np.asarray(info["qpos"], dtype=np.float64)
                - np.asarray(row["qpos_start"], dtype=np.float64)
            )
        )
    )
    qvel_error = float(
        np.max(
            np.abs(
                np.asarray(info["qvel"], dtype=np.float64)
                - np.asarray(row["qvel_start"], dtype=np.float64)
            )
        )
    )
    target_error = float(
        np.max(
            np.abs(
                np.asarray(env.unwrapped._data.mocap_pos, dtype=np.float64)
                - np.asarray(row["target_mocap_pos"], dtype=np.float64)
            )
        )
    )
    goal = np.asarray(info["goal"], dtype=np.uint8)
    return observation, info, goal, qpos_error, qvel_error, target_error


def object_geometry(env) -> dict:
    data = env.unwrapped._data
    positions = np.stack(
        [
            np.asarray(data.joint(f"object_joint_{index}").qpos[:3])
            for index in range(2)
        ]
    )
    targets = np.asarray(data.mocap_pos[:2]).copy()
    effector = np.asarray(
        data.site_xpos[env.unwrapped._attach_site_id]
    ).copy()
    distances = np.linalg.norm(positions - targets, axis=1)
    return {
        "object_positions": positions.tolist(),
        "target_positions": targets.tolist(),
        "effector_position": effector.tolist(),
        "object_target_distances": distances.tolist(),
        "max_object_target_distance": float(distances.max()),
    }


def validate_one(env, row: dict, parent_dir: Path) -> dict:
    observation, info, goal_image, qpos_error, qvel_error, target_error = (
        reset_visual(env, row)
    )
    goal_state = np.asarray(info["goal"], dtype=np.float32).copy()
    first = int(row["first_success_step"])
    actions = np.asarray(row["actions"], dtype=np.float32)
    if len(actions) < first:
        raise AssertionError("Recorded actions shorter than first success")
    prefix_length = first - 25
    if prefix_length < 0:
        return {
            "eligible": False,
            "reason": "FIRST_SUCCESS_BEFORE_25",
            "task_id": row["task_id"],
            "episode_id": row["episode_id"],
        }
    for action in actions[:prefix_length]:
        observation, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return {
                "eligible": False,
                "reason": "PREFIX_TERMINATED",
                "task_id": row["task_id"],
                "episode_id": row["episode_id"],
            }
    prefix_pixels = np.asarray(observation, dtype=np.uint8).copy()
    prefix_state = state_37d(env)
    prefix_qpos = np.asarray(info["qpos"], dtype=np.float64).copy()
    prefix_qvel = np.asarray(info["qvel"], dtype=np.float64).copy()
    prefix_target = np.asarray(
        env.unwrapped._data.mocap_pos, dtype=np.float64
    ).copy()
    prefix_geometry = object_geometry(env)
    prefix_depth = np.asarray(env.unwrapped.render(depth=True)).copy()
    prefix_segmentation = np.asarray(
        env.unwrapped.render(segmentation=True)
    ).copy()

    # Complete the entire fixed 25-step horizon even after first success.
    env.unwrapped._terminate_at_goal = False
    ever_success = False
    first_suffix_success = None
    success_history = []
    endpoint_pixels = depth = segmentation = None
    for index, action in enumerate(actions[first - 25 : first], start=1):
        observation, _, terminated, truncated, info = env.step(action)
        step_success = bool(info.get("success", 0))
        success_history.append(step_success)
        if step_success and not ever_success:
            ever_success = True
            first_suffix_success = index
        if terminated or truncated:
            raise AssertionError("Nonterminating replay unexpectedly terminated")
        if index == 25:
            endpoint_pixels = np.asarray(observation, dtype=np.uint8).copy()
            endpoint_state = state_37d(env)
            endpoint_qpos = np.asarray(info["qpos"], dtype=np.float64).copy()
            endpoint_qvel = np.asarray(info["qvel"], dtype=np.float64).copy()
            endpoint_target = np.asarray(
                env.unwrapped._data.mocap_pos, dtype=np.float64
            ).copy()
            depth = np.asarray(env.unwrapped.render(depth=True)).copy()
            segmentation = np.asarray(
                env.unwrapped.render(segmentation=True)
            ).copy()
            geometry = object_geometry(env)
    env.unwrapped._terminate_at_goal = True
    if endpoint_pixels is None:
        raise AssertionError("Fixed-25 endpoint missing")
    fixed_success = bool(success_history[-1])
    parent_key = f"t{int(row['task_id']):02d}_ep{int(row['episode_id']):03d}"
    ensure_dir(parent_dir)
    with guarded_write(parent_dir / "prefix.png").open("wb") as handle:
        Image.fromarray(prefix_pixels).save(handle, format="PNG")
    with guarded_write(parent_dir / "goal.png").open("wb") as handle:
        Image.fromarray(goal_image).save(handle, format="PNG")
    with guarded_write(parent_dir / "fixed25_endpoint.png").open("wb") as handle:
        Image.fromarray(endpoint_pixels).save(handle, format="PNG")
    with guarded_write(parent_dir / "states_v1.npz").open("wb") as handle:
        np.savez_compressed(
            handle,
            goal_state=goal_state,
            prefix_state=prefix_state,
            endpoint_state=endpoint_state,
            prefix_qpos=prefix_qpos,
            prefix_qvel=prefix_qvel,
            prefix_target=prefix_target,
            endpoint_qpos=endpoint_qpos,
            endpoint_qvel=endpoint_qvel,
            endpoint_target=endpoint_target,
            prefix_depth=prefix_depth,
            prefix_segmentation=prefix_segmentation,
            endpoint_depth=depth,
            endpoint_segmentation=segmentation,
            success_history=np.asarray(success_history, dtype=bool),
        )
    return {
        "eligible": bool(ever_success),
        "reason": "SELECTED" if ever_success else "SUFFIX_NOT_SUCCESSFUL",
        "task_id": int(row["task_id"]),
        "episode_id": int(row["episode_id"]),
        "task_index": int(row["task_index"]),
        "split": row["split"],
        "reset_seed": int(row["reset_seed"]),
        "recorded_first_success_step": first,
        "prefix_length": prefix_length,
        "expert_ever_success_25": ever_success,
        "expert_fixed25_success": fixed_success,
        "expert_first_suffix_success": first_suffix_success,
        "qpos_start_error": qpos_error,
        "qvel_start_error": qvel_error,
        "target_mocap_start_error": target_error,
        "goal_sha256": sha256(parent_dir / "goal.png"),
        "prefix_image_sha256": sha256(parent_dir / "prefix.png"),
        "endpoint_image_sha256": sha256(
            parent_dir / "fixed25_endpoint.png"
        ),
        "parent_key": parent_key,
        "parent_selection_hash": hashlib.sha256(
            f"C-PARENT-v1|{parent_key}|{row['reset_seed']}".encode("utf-8")
        ).hexdigest(),
        "prefix_geometry": prefix_geometry,
        "expert_endpoint_geometry": geometry,
        "raw_source": str(
            RUN_ROOT / "direct_bank_v2/episodes.jsonl"
        ),
        "parent_directory": str(parent_dir),
    }


def main() -> int:
    direct_root = RUN_ROOT / "direct_bank_v2"
    rows = [
        json.loads(line)
        for line in (direct_root / "episodes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    output_root = ensure_dir(RUN_ROOT / "parents_v2")
    env = cache_action_space(
        gym.make("visual-cube-double-v0", render_mode="rgb_array")
    )
    records = []
    try:
        for row in rows:
            if row["first_success_step"] is None:
                records.append(
                    {
                        "eligible": False,
                        "reason": "DIRECT_NOT_SUCCESSFUL",
                        "task_id": row["task_id"],
                        "episode_id": row["episode_id"],
                        "split": row["split"],
                    }
                )
                continue
            parent_key = (
                f"t{int(row['task_id']):02d}_ep{int(row['episode_id']):03d}"
            )
            record = validate_one(env, row, output_root / parent_key)
            records.append(record)
            print(
                json.dumps(
                    {
                        "parent": parent_key,
                        "eligible": record["eligible"],
                        "reason": record["reason"],
                    }
                ),
                flush=True,
            )
    finally:
        env.close()

    selected = []
    for split, limit in (("development", MAX_DEV), ("confirmation", MAX_CONFIRM)):
        eligible = sorted(
            [
                row
                for row in records
                if row.get("split") == split and row.get("eligible")
            ],
            key=lambda row: row["parent_selection_hash"],
        )
        selected.extend(eligible[:limit])
    selected_keys = {row["parent_key"] for row in selected}
    manifest = {
        "status": "FROZEN_BEFORE_MODEL_SCORING",
        "selection_rule": (
            "All direct successes with prefix>=25 and successful fixed-prefix "
            "25-action replay; within each predeclared split sort by "
            "sha256(C-PARENT-v1|parent_key|seed), take first 64 development "
            "and first 32 confirmation."
        ),
        "direct_bank": str(direct_root / "episodes.jsonl"),
        "direct_bank_sha256": sha256(direct_root / "episodes.jsonl"),
        "counts": dict(Counter(row["split"] for row in selected)),
        "eligible_counts": dict(
            Counter(
                row["split"]
                for row in records
                if row.get("eligible")
            )
        ),
        "rejected_counts": dict(
            Counter(
                row.get("reason", "UNKNOWN")
                for row in records
                if not row.get("eligible")
            )
        ),
        "parents": selected,
        "all_parent_validation": [
            {
                key: row.get(key)
                for key in (
                    "task_id",
                    "episode_id",
                    "split",
                    "eligible",
                    "reason",
                    "parent_key",
                )
            }
            for row in records
        ],
        "selected_parent_keys": sorted(selected_keys),
    }
    manifest_path = output_root / "parent_manifest_v2.json"
    write_json(manifest_path, manifest)
    summary = {
        "status": "completed",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "selected": len(selected),
        "selected_by_split": dict(Counter(row["split"] for row in selected)),
        "eligible_by_split": manifest["eligible_counts"],
        "rejected_counts": manifest["rejected_counts"],
        "gate_a_development_minimum": 32,
        "gate_a_confirmation_minimum": 16,
        "gate_a_pass": (
            manifest["counts"].get("development", 0) >= 32
            and manifest["counts"].get("confirmation", 0) >= 16
        ),
    }
    write_json(output_root / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
