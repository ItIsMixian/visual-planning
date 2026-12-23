#!/usr/bin/env python3
"""Generate and truth-replay confirmation candidates in one process per parent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

from paths import (
    DATASET,
    LEWM_POLICY,
    RUN_ROOT,
    ensure_dir,
    guarded_write,
    sha256,
    write_json,
)

import generate_candidate_pools as generation
import replay_candidate_pools as replay
from evaluate_cube_double_basecem_pilot import compute_action_stats, make_model
from sage.eval.cube import FixedScaler, image_transform


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-manifest", default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid shard")
    parent_manifest_path = (
        Path(args.parent_manifest)
        if args.parent_manifest
        else RUN_ROOT / "parents_v3/parent_manifest_v3_confirm_replayable.json"
    )
    manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    parents = [
        row for row in manifest["parents"] if row["split"] == "confirmation"
    ]
    parents = parents[args.shard_index :: args.shard_count]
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
    pool_root = ensure_dir(RUN_ROOT / "candidate_pools_v2/confirmation")
    replay_root = ensure_dir(RUN_ROOT / "candidate_replay_v3/confirmation")
    action_stats = compute_action_stats(DATASET)
    scaler = FixedScaler(action_stats["mean"], action_stats["std"])
    transform = image_transform(224, torch.bfloat16)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = make_model(
        LEWM_POLICY,
        device,
        generator=None,
        generator_stats={},
        prior=None,
        prior_stats={},
        lowdim_keys=[],
    )
    state_env = replay.get_env()
    visual_env = replay.get_visual_env()
    results = []
    for parent in parents:
        parent_key = parent["parent_key"]
        pool_path = pool_root / f"{parent_key}.npz"
        pool_meta_path = pool_root / f"{parent_key}.json"
        replay_path = replay_root / f"{parent_key}.npz"
        receipt_path = replay_root / f"{parent_key}.json"
        if replay_path.exists() and receipt_path.exists():
            results.append(json.loads(receipt_path.read_text(encoding="utf-8")))
            continue
        actions = np.asarray(
            direct[(parent["task_id"], parent["episode_id"])]["actions"],
            dtype=np.float32,
        )
        replay.reset_and_prefix(state_env, parent, actions)
        with np.load(
            Path(parent["parent_directory"]) / "states_v1.npz"
        ) as parent_state:
            state_error = max(
                float(
                    np.max(
                        np.abs(
                            np.asarray(state_env.unwrapped._data.qpos)
                            - np.asarray(parent_state["prefix_qpos"])
                        )
                    )
                ),
                float(
                    np.max(
                        np.abs(
                            np.asarray(state_env.unwrapped._data.qvel)
                            - np.asarray(parent_state["prefix_qvel"])
                        )
                    )
                ),
            )
        prefix_pixels, _ = replay.copy_state_and_render(
            state_env, visual_env
        )
        current_prefix_state = replay.state_37d(state_env)
        current_prefix_qpos = np.asarray(
            state_env.unwrapped._data.qpos, dtype=np.float64
        ).copy()
        current_prefix_qvel = np.asarray(
            state_env.unwrapped._data.qvel, dtype=np.float64
        ).copy()
        current_prefix_target = np.asarray(
            state_env.unwrapped._data.mocap_pos, dtype=np.float64
        ).copy()
        prefix_pixels_path = pool_root / f"{parent_key}_current.png"
        if not prefix_pixels_path.exists():
            with guarded_write(prefix_pixels_path).open("wb") as handle:
                Image.fromarray(prefix_pixels).save(handle, format="PNG")
        goal_image = np.asarray(
            Image.open(
                Path(parent["parent_directory"]) / "goal.png"
            ).convert("RGB")
        )
        if not pool_path.exists():
            current_t = generation.transform_pixels(
                prefix_pixels, transform, torch.bfloat16
            )[None, None].to(device)
            goal_t = generation.transform_pixels(
                goal_image, transform, torch.bfloat16
            )[None, None].to(device)
            solver = generation.RecordingGaussianCEM(
                model,
                candidates=300,
                rounds=30,
                elites=30,
                seed=int(parent["reset_seed"]) + 25_250,
                score_batch_size=16,
            )
            import stable_worldmodel as swm

            solver.configure(
                action_space=gym.spaces.Box(
                    low=-np.ones((1, 5), dtype=np.float32),
                    high=np.ones((1, 5), dtype=np.float32),
                ),
                n_envs=1,
                config=swm.PlanConfig(
                    horizon=5,
                    receding_horizon=5,
                    history_len=1,
                    action_block=5,
                    warm_start=False,
                ),
            )
            plan_info = {
                "pixels": current_t,
                "goal": goal_t,
                "_remaining_steps": torch.tensor(
                    [25.0], dtype=torch.float32, device=device
                ),
                "_option_duration_steps": torch.tensor(
                    [25.0], dtype=torch.float32, device=device
                ),
            }
            solver(plan_info)
            natural_normalized = (
                solver.recorded_candidates[0]
                .numpy()
                .reshape(300, 25, 5)
                .astype(np.float32)
            )
            natural_physical = scaler.inverse_transform(
                natural_normalized
            )
            clip_fraction = float(
                np.mean(np.abs(natural_physical) > 1.0)
            )
            natural_physical = np.clip(
                natural_physical, -1.0, 1.0
            ).astype(np.float32)
            natural_executed_normalized = (
                (natural_physical - scaler.mean) / scaler.std
            ).astype(np.float32).reshape(300, 5, 25)
            natural_costs_executed = generation.score_candidates(
                model,
                prefix_pixels,
                goal_image,
                natural_executed_normalized,
                transform,
                device,
            )
            expert = actions[
                int(parent["recorded_first_success_step"]) - 25 :
                int(parent["recorded_first_success_step"])
            ]
            artificial_names, artificial_physical = (
                generation.artificial_candidates(
                    expert, int(parent["reset_seed"]) + 26_260
                )
            )
            artificial_normalized = (
                (artificial_physical - scaler.mean) / scaler.std
            ).astype(np.float32).reshape(
                len(artificial_physical), 5, 25
            )
            artificial_costs = generation.score_candidates(
                model,
                prefix_pixels,
                goal_image,
                artificial_normalized,
                transform,
                device,
            )
            all_actions = np.concatenate(
                [natural_physical, artificial_physical], axis=0
            ).astype(np.float32)
            all_costs = np.concatenate(
                [natural_costs_executed, artificial_costs]
            ).astype(np.float64)
            source = np.asarray(
                ["natural_cem_final_round"] * 300 + artificial_names,
                dtype=object,
            )
            with guarded_write(pool_path).open("wb") as handle:
                np.savez_compressed(
                    handle,
                    actions=all_actions,
                    predicted_cost=all_costs,
                    source=source,
                    natural_solver_cost=(
                        solver.recorded_costs[0].numpy().astype(np.float64)
                    ),
                    natural_clip_fraction=np.asarray(clip_fraction),
                    expert=expert.astype(np.float32),
                )
            write_json(
                pool_meta_path,
                {
                    "parent_key": parent_key,
                    "task_id": parent["task_id"],
                    "episode_id": parent["episode_id"],
                    "split": "confirmation",
                    "reset_seed": parent["reset_seed"],
                    "prefix_length": parent["prefix_length"],
                    "pool_path": str(pool_path),
                    "pool_sha256": sha256(pool_path),
                    "current_pixels": str(prefix_pixels_path),
                    "goal_pixels": str(
                        Path(parent["parent_directory"]) / "goal.png"
                    ),
                    "natural_candidates": 300,
                    "artificial_candidates": len(artificial_names),
                    "total_candidates": len(all_actions),
                    "natural_clip_fraction": clip_fraction,
                    "model_checkpoint": str(LEWM_POLICY),
                    "model_checkpoint_sha256": sha256(LEWM_POLICY),
                },
            )
        with np.load(pool_path, allow_pickle=True) as pool:
            actions_pool = np.asarray(pool["actions"], dtype=np.float32)
            source = np.asarray(pool["source"], dtype=str)
            predicted_cost = np.asarray(
                pool["predicted_cost"], dtype=np.float64
            )
            natural_solver_cost = np.asarray(
                pool["natural_solver_cost"], dtype=np.float64
            )
        rows = []
        for candidate in actions_pool:
            replay.reset_and_prefix(state_env, parent, actions)
            rows.append(
                replay.replay_candidate(
                    state_env, np.asarray([]), candidate, restore=False
                )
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
                -1
                if row["first_success_step"] is None
                else row["first_success_step"]
                for row in rows
            ],
            dtype=np.int16,
        )
        prefix_image = np.asarray(prefix_pixels, dtype=np.uint8)
        goal_cube_mask = replay.goal_cube_mask(
            state_env,
            visual_env,
            np.asarray(
                parent["prefix_geometry"]["target_positions"],
                dtype=np.float64,
            ),
        )
        with guarded_write(replay_path).open("wb") as handle:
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
                goal_cube_mask=goal_cube_mask,
                prefix_state=current_prefix_state,
                prefix_qpos=current_prefix_qpos,
                prefix_qvel=current_prefix_qvel,
                prefix_target=current_prefix_target,
            )
        expert_indices = np.flatnonzero(source == "expert_suffix")
        expert_success = bool(
            len(expert_indices) and ever_success[expert_indices[0]]
        )
        receipt = {
            "parent_key": parent_key,
            "task_id": parent["task_id"],
            "episode_id": parent["episode_id"],
            "split": "confirmation",
            "candidates": len(rows),
            "natural_candidates": 300,
            "artificial_candidates": len(rows) - 300,
            "ever_success_candidates": int(ever_success.sum()),
            "fixed25_success_candidates": int(fixed_success.sum()),
            "completed_fixed25_candidates": int(completed_fixed25.sum()),
            "expert_success": expert_success,
            "cross_process_prefix_state_max_error": state_error,
            "pool_path": str(pool_path),
            "pool_sha256": sha256(pool_path),
            "replay_path": str(replay_path),
            "replay_sha256_after_write": sha256(replay_path),
        }
        write_json(receipt_path, receipt)
        results.append(receipt)
        print(json.dumps(receipt), flush=True)
    summary = {
        "status": "completed",
        "parents": len(results),
        "valid_expert_parents": sum(row["expert_success"] for row in results),
        "candidates": sum(row["candidates"] for row in results),
        "ever_success_candidates": sum(
            row["ever_success_candidates"] for row in results
        ),
        "max_cross_process_prefix_state_error": max(
            row["cross_process_prefix_state_max_error"] for row in results
        ),
        "results": results,
    }
    summary_name = (
        "summary.json"
        if args.shard_count == 1
        else f"summary_shard_{args.shard_index:02d}_of_{args.shard_count:02d}.json"
    )
    write_json(replay_root / summary_name, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
