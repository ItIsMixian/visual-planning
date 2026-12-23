#!/usr/bin/env python3
"""Replay every candidate from a full-prefix simulator snapshot."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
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


_ENV = None
_VISUAL_ENV = None
_DIRECT_MAP = None


def cache_action_space(env):
    cls = env.unwrapped.__class__
    if getattr(cls, "_c_line_replay_cached", False):
        return env
    original = cls.action_space

    def cached(self):
        if not hasattr(self, "_c_line_replay_box"):
            self._c_line_replay_box = original.fget(self)
        return self._c_line_replay_box

    cls.action_space = property(cached)
    cls._c_line_replay_cached = True
    return env


def get_env():
    global _ENV
    if _ENV is None:
        _ENV = cache_action_space(gym.make("cube-double-v0"))
    return _ENV


def get_visual_env():
    global _VISUAL_ENV
    if _VISUAL_ENV is None:
        _VISUAL_ENV = cache_action_space(
            gym.make("visual-cube-double-v0", render_mode="rgb_array")
        )
        _VISUAL_ENV.reset(seed=0, options={"task_id": 1, "render_goal": False})
    return _VISUAL_ENV


def copy_state_and_render(state_env, visual_env) -> tuple[np.ndarray, np.ndarray]:
    source = state_env.unwrapped._data
    target = visual_env.unwrapped._data
    target.qpos[:] = source.qpos
    target.qvel[:] = source.qvel
    target.mocap_pos[:] = source.mocap_pos
    target.mocap_quat[:] = source.mocap_quat
    mujoco.mj_forward(visual_env.unwrapped._model, target)
    pixels = np.asarray(
        visual_env.unwrapped.render(camera="front_pixels"),
        dtype=np.uint8,
    ).copy()
    segmentation = np.asarray(
        visual_env.unwrapped.render(
            camera="front_pixels", segmentation=True
        )
    ).copy()
    return pixels, segmentation


def state_37d(env) -> np.ndarray:
    old = env.unwrapped._ob_type
    env.unwrapped._ob_type = "states"
    try:
        return np.asarray(
            env.unwrapped.compute_observation(), dtype=np.float32
        ).copy()
    finally:
        env.unwrapped._ob_type = old


def geometry(env) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = env.unwrapped._data
    positions = np.stack(
        [
            np.asarray(data.joint(f"object_joint_{index}").qpos[:3])
            for index in range(2)
        ]
    )
    targets = np.asarray(data.mocap_pos[:2]).copy()
    distances = np.linalg.norm(positions - targets, axis=1)
    effector = np.asarray(
        data.site_xpos[env.unwrapped._attach_site_id]
    ).copy()
    return positions, targets, distances, effector


def cube_mask(env, segmentation: np.ndarray) -> np.ndarray:
    ids = [
        int(value)
        for group in env.unwrapped._cube_geom_ids_list
        for value in group
    ]
    geom_ids = np.asarray(segmentation)
    if geom_ids.ndim == 3:
        geom_ids = geom_ids[..., 0]
    return np.isin(geom_ids, ids)


def restore_full_state(env, state: np.ndarray) -> None:
    mujoco.mj_setState(
        env.unwrapped._model,
        env.unwrapped._data,
        state,
        mujoco.mjtState.mjSTATE_FULLPHYSICS,
    )
    mujoco.mj_forward(env.unwrapped._model, env.unwrapped._data)
    env.unwrapped._success = False


def replay_candidate(
    env,
    snapshot: np.ndarray,
    candidate: np.ndarray,
    *,
    restore: bool = True,
) -> dict:
    visual_env = get_visual_env()
    if restore:
        restore_full_state(env, snapshot)
    env.unwrapped._terminate_at_goal = False
    history = []
    first_success = None
    endpoint_pixels = None
    endpoint_state = None
    endpoint_qpos = None
    endpoint_qvel = None
    endpoint_target = None
    endpoint_cube_mask = None
    positions = targets = distances = effector = None
    completed_fixed25 = False
    executed_steps = 0
    for step, action in enumerate(candidate, start=1):
        observation, _, terminated, truncated, info = env.step(
            np.asarray(action, dtype=np.float32)
        )
        success = bool(info.get("success", 0))
        history.append(success)
        if success and first_success is None:
            first_success = step
        executed_steps = step
        if step == 25:
            endpoint_pixels, endpoint_segmentation = copy_state_and_render(
                env, visual_env
            )
            endpoint_state = state_37d(env)
            endpoint_qpos = np.asarray(
                info["qpos"], dtype=np.float64
            ).copy()
            endpoint_qvel = np.asarray(
                info["qvel"], dtype=np.float64
            ).copy()
            endpoint_target = np.asarray(
                env.unwrapped._data.mocap_pos, dtype=np.float64
            ).copy()
            endpoint_cube_mask = cube_mask(env, endpoint_segmentation)
            positions, targets, distances, effector = geometry(env)
            completed_fixed25 = True
        if terminated or truncated:
            endpoint_pixels, endpoint_segmentation = copy_state_and_render(
                env, visual_env
            )
            endpoint_state = state_37d(env)
            endpoint_qpos = np.asarray(
                info["qpos"], dtype=np.float64
            ).copy()
            endpoint_qvel = np.asarray(
                info["qvel"], dtype=np.float64
            ).copy()
            endpoint_target = np.asarray(
                env.unwrapped._data.mocap_pos, dtype=np.float64
            ).copy()
            endpoint_cube_mask = cube_mask(env, endpoint_segmentation)
            positions, targets, distances, effector = geometry(env)
            break
    env.unwrapped._terminate_at_goal = True
    return {
        "ever_success": first_success is not None,
        "fixed25_success": bool(completed_fixed25 and history[-1]),
        "completed_fixed25": completed_fixed25,
        "executed_steps": executed_steps,
        "first_success_step": first_success,
        "success_history": np.pad(
            np.asarray(history, dtype=np.uint8),
            (0, 25 - len(history)),
        ),
        "endpoint_pixels": endpoint_pixels,
        "endpoint_state": endpoint_state,
        "endpoint_qpos": endpoint_qpos,
        "endpoint_qvel": endpoint_qvel,
        "endpoint_target": endpoint_target,
        "endpoint_cube_mask": endpoint_cube_mask,
        "object_positions": positions,
        "target_positions": targets,
        "object_target_distances": distances,
        "max_object_target_distance": float(distances.max()),
        "effector_position": effector,
    }


def reset_and_prefix(
    env,
    parent: dict,
    actions: np.ndarray,
    *,
    validate: bool = False,
):
    seed = int(parent["reset_seed"])
    env.action_space.seed(seed)
    observation, info = env.reset(
        seed=seed,
        options={"task_id": int(parent["task_id"]), "render_goal": False},
    )
    goal_image = np.asarray(info["goal"], dtype=np.uint8).copy()
    if validate:
        with np.load(
            Path(parent["parent_directory"]) / "states_v1.npz"
        ) as state:
            expected_goal_state = np.asarray(
                state["goal_state"], dtype=np.float32
            )
            expected_qpos = np.asarray(
                state["prefix_qpos"], dtype=np.float64
            )
            expected_qvel = np.asarray(
                state["prefix_qvel"], dtype=np.float64
            )
            expected_target = np.asarray(
                state["prefix_target"], dtype=np.float64
            )
    for action in actions[: int(parent["prefix_length"])]:
        observation, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            raise AssertionError("Prefix terminated")
    if validate:
        if max(
            float(np.max(np.abs(np.asarray(info["qpos"]) - expected_qpos))),
            float(np.max(np.abs(np.asarray(info["qvel"]) - expected_qvel))),
            float(
                np.max(
                    np.abs(
                        np.asarray(env.unwrapped._data.mocap_pos)
                        - expected_target
                    )
                )
            ),
        ) > 1e-6:
            raise AssertionError(
                f"Independent prefix state mismatch for {parent['parent_key']}"
            )
    return observation, info, goal_image


def goal_cube_mask(env, visual_env, targets: np.ndarray) -> np.ndarray:
    data = env.unwrapped._data
    saved = np.empty(
        mujoco.mj_stateSize(
            env.unwrapped._model, mujoco.mjtState.mjSTATE_FULLPHYSICS
        ),
        dtype=np.float64,
    )
    mujoco.mj_getState(
        env.unwrapped._model,
        data,
        saved,
        mujoco.mjtState.mjSTATE_FULLPHYSICS,
    )
    for index, target in enumerate(targets):
        joint = data.joint(f"object_joint_{index}")
        joint.qpos[:3] = target
        joint.qpos[3:] = np.asarray([1.0, 0.0, 0.0, 0.0])
    mujoco.mj_forward(env.unwrapped._model, data)
    visual_data = visual_env.unwrapped._data
    visual_data.qpos[:] = data.qpos
    visual_data.qvel[:] = data.qvel
    visual_data.mocap_pos[:] = data.mocap_pos
    visual_data.mocap_quat[:] = data.mocap_quat
    mujoco.mj_forward(visual_env.unwrapped._model, visual_data)
    segmentation = np.asarray(
        visual_env.unwrapped.render(
            camera="front_pixels", segmentation=True
        )
    )
    mask = cube_mask(visual_env, segmentation)
    restore_full_state(env, saved)
    return mask


def process_parent(
    parent: dict,
    direct_row: dict,
    split: str,
) -> dict:
    candidate_dir = RUN_ROOT / f"candidate_pools_v1/{split}"
    pool_path = candidate_dir / f"{parent['parent_key']}.npz"
    metadata_path = candidate_dir / f"{parent['parent_key']}.json"
    output_dir = ensure_dir(
        RUN_ROOT / f"candidate_replay_v2/{split}"
    )
    output_path = output_dir / f"{parent['parent_key']}.npz"
    receipt_path = output_dir / f"{parent['parent_key']}.json"
    if output_path.exists() and receipt_path.exists():
        return json.loads(receipt_path.read_text(encoding="utf-8"))

    pool_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(pool_path, allow_pickle=True) as pool:
        actions_pool = np.asarray(pool["actions"], dtype=np.float32)
        source = np.asarray(pool["source"], dtype=str)
        predicted_cost = np.asarray(pool["predicted_cost"], dtype=np.float64)
        natural_solver_cost = np.asarray(
            pool["natural_solver_cost"], dtype=np.float64
        )
    direct_actions = np.asarray(direct_row["actions"], dtype=np.float32)
    env = get_env()
    visual_env = get_visual_env()
    reset_and_prefix(env, parent, direct_actions, validate=True)
    prefix_image = np.asarray(
        Image.open(
            Path(parent["parent_directory"]) / "prefix.png"
        ).convert("RGB")
    )
    goal_image = np.asarray(
        Image.open(
            Path(parent["parent_directory"]) / "goal.png"
        ).convert("RGB")
    )
    prefix_positions, prefix_targets, _, _ = geometry(env)
    goal_mask = goal_cube_mask(env, visual_env, prefix_targets)
    snapshot = np.empty(
        mujoco.mj_stateSize(
            env.unwrapped._model, mujoco.mjtState.mjSTATE_FULLPHYSICS
        ),
        dtype=np.float64,
    )
    mujoco.mj_getState(
        env.unwrapped._model,
        env.unwrapped._data,
        snapshot,
        mujoco.mjtState.mjSTATE_FULLPHYSICS,
    )

    expert_index = int(np.flatnonzero(source == "expert_suffix")[0])
    reset_and_prefix(env, parent, direct_actions)
    first = replay_candidate(
        env, snapshot, actions_pool[expert_index], restore=False
    )
    reset_and_prefix(env, parent, direct_actions)
    second = replay_candidate(
        env, snapshot, actions_pool[expert_index], restore=False
    )
    snapshot_validation = {
        "method": "INDEPENDENT_FRESH_RESET_PREFIX_REPLAY",
        "success_match": first["ever_success"] == second["ever_success"],
        "fixed25_success_match": (
            first["fixed25_success"] == second["fixed25_success"]
        ),
        "endpoint_qpos_max_abs_error": float(
            np.max(
                np.abs(first["endpoint_qpos"] - second["endpoint_qpos"])
            )
        ),
        "endpoint_pixels_equal": bool(
            np.array_equal(
                first["endpoint_pixels"], second["endpoint_pixels"]
            )
        ),
    }
    if not all(
        [
            snapshot_validation["success_match"],
            snapshot_validation["fixed25_success_match"],
        ]
    ):
        raise AssertionError(f"Snapshot validation failed: {parent['parent_key']}")

    rows = []
    for action in actions_pool:
        reset_and_prefix(env, parent, direct_actions)
        rows.append(
            replay_candidate(env, snapshot, action, restore=False)
        )
    ever_success = np.asarray(
        [row["ever_success"] for row in rows], dtype=bool
    )
    fixed_success = np.asarray(
        [row["fixed25_success"] for row in rows], dtype=bool
    )
    completed_fixed25 = np.asarray(
        [row["completed_fixed25"] for row in rows], dtype=bool
    )
    executed_steps = np.asarray(
        [row["executed_steps"] for row in rows], dtype=np.int16
    )
    first_success = np.asarray(
        [
            -1 if row["first_success_step"] is None else row["first_success_step"]
            for row in rows
        ],
        dtype=np.int16,
    )
    with guarded_write(output_path).open("wb") as handle:
        np.savez_compressed(
            handle,
            source=source,
            predicted_cost=predicted_cost,
            natural_solver_cost=natural_solver_cost,
            ever_success=ever_success,
            fixed25_success=fixed_success,
            completed_fixed25=completed_fixed25,
            executed_steps=executed_steps,
            first_success_step=first_success,
            success_history=np.stack(
                [row["success_history"] for row in rows]
            ),
            endpoint_pixels=np.stack(
                [row["endpoint_pixels"] for row in rows]
            ),
            endpoint_state=np.stack(
                [row["endpoint_state"] for row in rows]
            ),
            endpoint_qpos=np.stack(
                [row["endpoint_qpos"] for row in rows]
            ),
            endpoint_qvel=np.stack(
                [row["endpoint_qvel"] for row in rows]
            ),
            endpoint_target=np.stack(
                [row["endpoint_target"] for row in rows]
            ),
            endpoint_cube_mask=np.stack(
                [row["endpoint_cube_mask"] for row in rows]
            ),
            object_positions=np.stack(
                [row["object_positions"] for row in rows]
            ),
            target_positions=np.stack(
                [row["target_positions"] for row in rows]
            ),
            object_target_distances=np.stack(
                [row["object_target_distances"] for row in rows]
            ),
            max_object_target_distance=np.asarray(
                [row["max_object_target_distance"] for row in rows]
            ),
            effector_position=np.stack(
                [row["effector_position"] for row in rows]
            ),
            prefix_image=prefix_image,
            goal_image=goal_image,
            goal_cube_mask=goal_mask,
            prefix_positions=prefix_positions,
            prefix_targets=prefix_targets,
        )
    receipt = {
        "parent_key": parent["parent_key"],
        "task_id": parent["task_id"],
        "episode_id": parent["episode_id"],
        "split": split,
        "candidates": len(rows),
        "natural_candidates": 300,
        "artificial_candidates": len(rows) - 300,
        "ever_success_candidates": int(ever_success.sum()),
        "fixed25_success_candidates": int(fixed_success.sum()),
        "completed_fixed25_candidates": int(completed_fixed25.sum()),
        "pool_path": str(pool_path),
        "pool_sha256": sha256(pool_path),
        "replay_path": str(output_path),
        "replay_sha256_after_write": sha256(output_path),
        "snapshot_validation": snapshot_validation,
    }
    write_json(receipt_path, receipt)
    print(
        json.dumps(
            {
                "parent": parent["parent_key"],
                "ever": receipt["ever_success_candidates"],
                "fixed25": receipt["fixed25_success_candidates"],
            }
        ),
        flush=True,
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=("development", "confirmation"), required=True
    )
    parser.add_argument("--parent-manifest", default=None)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    parent_manifest_path = (
        Path(args.parent_manifest)
        if args.parent_manifest
        else RUN_ROOT / "parents_v2/parent_manifest_v2.json"
    )
    parent_manifest = json.loads(
        parent_manifest_path.read_text(encoding="utf-8")
    )
    parents = [
        row
        for row in parent_manifest["parents"]
        if row["split"] == args.split
    ]
    direct_rows = [
        json.loads(line)
        for line in (RUN_ROOT / "direct_bank_v2/episodes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    direct_map = {
        (row["task_id"], row["episode_id"]): {"actions": row["actions"]}
        for row in direct_rows
    }
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_parent,
                parent,
                direct_map[(parent["task_id"], parent["episode_id"])],
                args.split,
            ): parent
            for parent in parents
        }
        for future in as_completed(futures):
            results.append(future.result())
    summary = {
        "status": "completed",
        "split": args.split,
        "parents": len(results),
        "candidates": sum(row["candidates"] for row in results),
        "ever_success_candidates": sum(
            row["ever_success_candidates"] for row in results
        ),
        "fixed25_success_candidates": sum(
            row["fixed25_success_candidates"] for row in results
        ),
        "snapshot_validation_all": all(
            row["snapshot_validation"]["success_match"]
            and row["snapshot_validation"]["fixed25_success_match"]
            for row in results
        ),
        "results": sorted(results, key=lambda row: row["parent_key"]),
    }
    write_json(
        RUN_ROOT / f"candidate_replay_v2/{args.split}/summary.json",
        summary,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
