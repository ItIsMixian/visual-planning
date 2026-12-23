#!/usr/bin/env python3
"""Preflight confirmation parents in isolated fresh visual environments."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np
from PIL import Image

from paths import OGBENCH_VENDOR, RUN_ROOT, ensure_dir, write_json


sys.path.insert(0, str(OGBENCH_VENDOR))
import ogbench  # noqa: F401,E402


def cache_action_space(env):
    cls = env.unwrapped.__class__
    if getattr(cls, "_c_line_filter_cached", False):
        return env
    original = cls.action_space

    def cached(self):
        if not hasattr(self, "_c_line_filter_box"):
            self._c_line_filter_box = original.fget(self)
        return self._c_line_filter_box

    cls.action_space = property(cached)
    cls._c_line_filter_cached = True
    return env


def main() -> int:
    source_path = RUN_ROOT / "parents_v2/parent_manifest_v2.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    direct = {
        (row["task_id"], row["episode_id"]): row
        for row in (
            json.loads(line)
            for line in (RUN_ROOT / "direct_bank_v2/episodes.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        )
    }
    rows = []
    selected = []
    for parent in source["parents"]:
        if parent["split"] != "confirmation":
            selected.append(parent)
            continue
        env = cache_action_space(
            gym.make("visual-cube-double-v0", render_mode="rgb_array")
        )
        reason = "STABLE"
        qpos_error = qvel_error = target_error = prefix_pixel_error = goal_pixel_error = None
        try:
            seed = int(parent["reset_seed"])
            env.action_space.seed(seed)
            observation, info = env.reset(
                seed=seed,
                options={
                    "task_id": int(parent["task_id"]),
                    "render_goal": False,
                },
            )
            goal = np.asarray(info["goal"], dtype=np.uint8)
            expected_goal = np.asarray(
                Image.open(
                    Path(parent["parent_directory"]) / "goal.png"
                ).convert("RGB")
            )
            actions = np.asarray(
                direct[(parent["task_id"], parent["episode_id"])]["actions"],
                dtype=np.float32,
            )
            for action in actions[: int(parent["prefix_length"])]:
                observation, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    reason = "PREFIX_TERMINATED_OR_TRUNCATED"
                    break
            if reason == "STABLE":
                prefix = np.asarray(observation, dtype=np.uint8)
                expected_prefix = np.asarray(
                    Image.open(
                        Path(parent["parent_directory"]) / "prefix.png"
                    ).convert("RGB")
                )
                with np.load(
                    Path(parent["parent_directory"]) / "states_v1.npz"
                ) as state:
                    qpos_error = float(
                        np.max(
                            np.abs(
                                np.asarray(info["qpos"])
                                - np.asarray(state["prefix_qpos"])
                            )
                        )
                    )
                    qvel_error = float(
                        np.max(
                            np.abs(
                                np.asarray(info["qvel"])
                                - np.asarray(state["prefix_qvel"])
                            )
                        )
                    )
                    target_error = float(
                        np.max(
                            np.abs(
                                np.asarray(env.unwrapped._data.mocap_pos)
                                - np.asarray(state["prefix_target"])
                            )
                        )
                    )
                if max(qpos_error, qvel_error, target_error) > 1e-6:
                    reason = "PREFIX_STATE_MISMATCH"
                elif not np.array_equal(goal, expected_goal):
                    reason = "GOAL_RESET_MISMATCH"
                elif not np.array_equal(prefix, expected_prefix):
                    reason = "PREFIX_RESET_MISMATCH"
                qpos_error = qpos_error
                qvel_error = qvel_error
                target_error = target_error
                goal_pixel_error = int(
                    np.max(
                        np.abs(
                            goal.astype(np.int16)
                            - expected_goal.astype(np.int16)
                        )
                    )
                )
                prefix_pixel_error = int(
                    np.max(
                        np.abs(
                            prefix.astype(np.int16)
                            - expected_prefix.astype(np.int16)
                        )
                    )
                )
        finally:
            env.close()
        rows.append(
            {
                "parent_key": parent["parent_key"],
                "task_id": parent["task_id"],
                "episode_id": parent["episode_id"],
                "stable": reason == "STABLE",
                "reason": reason,
                "qpos_error": qpos_error,
                "qvel_error": qvel_error,
                "target_error": target_error,
                "goal_pixel_max_error": goal_pixel_error,
                "prefix_pixel_max_error": prefix_pixel_error,
            }
        )
        if reason == "STABLE":
            selected.append(parent)
    output_root = ensure_dir(RUN_ROOT / "parents_v6")
    payload = {
        **source,
        "status": "FROZEN_BEFORE_CONFIRMATION_MODEL_SCORING",
        "derived_from": str(source_path),
        "confirmation_preflight": rows,
        "confirmation_stable": sum(row["stable"] for row in rows),
        "confirmation_total": len(rows),
        "parents": selected,
    }
    output = output_root / "parent_manifest_v6_confirm_replayable.json"
    write_json(output, payload)
    summary = {
        "manifest": str(output),
        "confirmation_stable": payload["confirmation_stable"],
        "confirmation_total": len(rows),
        "unstable": [row for row in rows if not row["stable"]],
        "gate_a_confirmation_minimum": 16,
        "gate_a_pass": payload["confirmation_stable"] >= 16,
    }
    write_json(output_root / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
