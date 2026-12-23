#!/usr/bin/env python3
"""Generate direct-policy trajectories for the frozen C-line start bank."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")

import jax
import numpy as np

from paths import (
    OGBENCH_SCRIPTS,
    RUN_ROOT,
    STATE_POLICY,
    ensure_dir,
    guarded_write,
    sha256,
    write_json,
)


sys.path.insert(0, str(OGBENCH_SCRIPTS))


def cache_action_space(env):
    cls = env.unwrapped.__class__
    if getattr(cls, "_c_line_cached_action_space", False):
        return env
    original = cls.action_space

    def cached(self):
        if not hasattr(self, "_c_line_action_space_box"):
            self._c_line_action_space_box = original.fget(self)
        return self._c_line_action_space_box

    cls.action_space = property(cached)
    cls._c_line_cached_action_space = True
    return env


def array_digest(array: np.ndarray) -> str:
    value = np.ascontiguousarray(np.asarray(array))
    return hashlib.sha256(value.tobytes()).hexdigest()


def main() -> int:
    start_bank_path = RUN_ROOT / "start_bank_v1/start_bank.json"
    start_bank = json.loads(start_bank_path.read_text(encoding="utf-8"))
    output_dir = ensure_dir(RUN_ROOT / "direct_bank_v2")
    records_dir = ensure_dir(output_dir / "records")
    episodes_path = output_dir / "episodes.jsonl"
    completed = set()
    records = []
    legacy_path = RUN_ROOT / "direct_bank_v1/episodes.jsonl"
    for record_path in sorted(records_dir.glob("*.json")):
        row = json.loads(record_path.read_text(encoding="utf-8"))
        records.append(row)
        completed.add((int(row["task_id"]), int(row["episode_id"])))
    if legacy_path.exists():
        for line in legacy_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (int(row["task_id"]), int(row["episode_id"]))
            if key in completed:
                continue
            records.append(row)
            completed.add(key)
            write_json(
                records_dir
                / f"t{key[0]:02d}_ep{key[1]:03d}.json",
                row,
            )

    module = importlib.import_module("evaluate_state_direct_pairs")
    agent, flags, env = module.load_agent(STATE_POLICY)
    cache_action_space(env)
    started = time.time()
    try:
        for item in start_bank["episodes"]:
            key = (int(item["task_id"]), int(item["episode_id"]))
            if key in completed:
                continue
            seed = int(item["reset_seed"])
            env.action_space.seed(seed)
            observation, info = env.reset(
                seed=seed,
                options={"task_id": key[0], "render_goal": False},
            )
            goal = np.asarray(info["goal"], dtype=np.float32).copy()
            qpos = np.asarray(info["qpos"], dtype=np.float64).copy()
            qvel = np.asarray(info["qvel"], dtype=np.float64).copy()
            target_mocap = np.asarray(
                env.unwrapped._data.mocap_pos, dtype=np.float64
            ).copy()
            actions = []
            first_success = None
            success = 0
            terminated = truncated = False
            trajectory_states = []
            for step in range(500):
                action = agent.sample_actions(
                    observations=observation,
                    goals=goal,
                    seed=jax.random.PRNGKey(seed + step + 1),
                    temperature=0.0,
                )
                action = np.clip(
                    np.asarray(jax.device_get(action), dtype=np.float32),
                    -1.0,
                    1.0,
                )
                actions.append(action.tolist())
                observation, _, terminated, truncated, info = env.step(action)
                success = int(info.get("success", 0))
                if success and first_success is None:
                    first_success = step + 1
                trajectory_states.append(
                    {
                        "step": step + 1,
                        "success": bool(success),
                        "qpos": np.asarray(
                            info["qpos"], dtype=np.float64
                        ).tolist(),
                        "qvel": np.asarray(
                            info["qvel"], dtype=np.float64
                        ).tolist(),
                        "target_mocap_pos": np.asarray(
                            env.unwrapped._data.mocap_pos,
                            dtype=np.float64,
                        ).tolist(),
                    }
                )
                if terminated or truncated:
                    break
            record = {
                "task_id": key[0],
                "episode_id": key[1],
                "task_index": int(item["task_index"]),
                "split": item["split"],
                "reset_seed": seed,
                "success": bool(success),
                "first_success_step": first_success,
                "executed_steps": step + 1,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "goal_state": goal.tolist(),
                "goal_sha256": array_digest(goal),
                "qpos_start": qpos.tolist(),
                "qpos_sha256": array_digest(qpos),
                "qvel_start": qvel.tolist(),
                "qvel_sha256": array_digest(qvel),
                "target_mocap_pos": target_mocap.tolist(),
                "target_mocap_sha256": array_digest(target_mocap),
                "actions": actions,
                "trajectory_states": trajectory_states,
            }
            record_path = records_dir / f"t{key[0]:02d}_ep{key[1]:03d}.json"
            write_json(record_path, record)
            records.append(record)
            completed.add(key)
            print(
                json.dumps(
                    {
                        "completed": list(key),
                        "success": record["success"],
                        "first_success_step": first_success,
                    }
                ),
                flush=True,
            )
    finally:
        env.close()

    if len(records) != len(start_bank["episodes"]):
        raise AssertionError(
            f"Incomplete direct bank: {len(records)}/{len(start_bank['episodes'])}"
        )
    counts = Counter(row["split"] for row in records)
    successes = Counter(
        row["split"] for row in records if row["first_success_step"] is not None
    )
    records.sort(key=lambda row: (row["task_id"], row["episode_id"]))
    episodes_path = guarded_write(episodes_path)
    episodes_path.write_text(
        "".join(json.dumps(row) + "\n" for row in records),
        encoding="utf-8",
    )
    summary = {
        "status": "completed",
        "start_bank": str(start_bank_path),
        "start_bank_sha256": sha256(start_bank_path),
        "checkpoint": str(STATE_POLICY),
        "checkpoint_sha256": sha256(STATE_POLICY),
        "env_name": flags["env_name"],
        "episodes": len(records),
        "counts_by_split": dict(counts),
        "successes_by_split": dict(successes),
        "success_episodes": sum(successes.values()),
        "elapsed_s": time.time() - started,
        "raw_episodes": str(episodes_path),
        "per_episode_records": str(records_dir),
    }
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
