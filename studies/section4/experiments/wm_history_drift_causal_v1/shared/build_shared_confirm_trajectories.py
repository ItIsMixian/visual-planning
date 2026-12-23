"""Replay each physical confirmation candidate once and cache trajectories."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

import stable_worldmodel as swm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    NATIVE_POLICY,
    REPORT_ROOT,
    RUN_ROOT,
    ensure_dir,
    guard_read,
    guard_write,
    write_json_new,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner-seed", type=int, required=True)
    parser.add_argument("--scene-start", type=int, default=0)
    parser.add_argument("--scene-end", type=int, default=85)
    parser.add_argument(
        "--run-id", default="confirm_physics_v2",
        help="Versioned cache directory under runs/.../shared/.",
    )
    args = parser.parse_args()
    manifest = json.loads(
        guard_read(REPORT_ROOT / "confirm_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    scenes = manifest["scenes"]
    candidate_dir = (
        RUN_ROOT
        / "shared/confirm_candidates"
        / f"seed{args.planner_seed}"
    )
    payload = np.load(
        guard_read(candidate_dir / "candidates.npz"),
        allow_pickle=False,
    )
    normalized = np.asarray(payload["candidates"], dtype=np.float32)
    native_policy = yaml.safe_load(
        guard_read(NATIVE_POLICY).read_text(encoding="utf-8")
    )
    action_scale = np.asarray(
        native_policy["action_scaler"]["scale"], dtype=np.float32
    )
    action_mean = np.asarray(
        native_policy["action_scaler"]["mean"], dtype=np.float32
    )
    physical = (
        normalized.reshape(-1, 2) * action_scale + action_mean
    ).reshape(len(scenes), 62, 25, 2)
    output_dir = ensure_dir(
        RUN_ROOT
        / "shared"
        / args.run_id
        / f"seed{args.planner_seed}"
    )
    started = time.perf_counter()
    end = min(args.scene_end, len(scenes))
    for scene_index in range(args.scene_start, end):
        output_path = output_dir / f"context_{scene_index:03d}.npz"
        if output_path.exists():
            print(
                json.dumps(
                    {
                        "seed": args.planner_seed,
                        "scene_index": scene_index,
                        "cached": True,
                    }
                ),
                flush=True,
            )
            continue
        scene = scenes[scene_index]
        world = swm.World(
            "swm/PushT-v1",
            num_envs=62,
            image_shape=(224, 224),
            max_episode_steps=50,
        )
        world.reset(
            seed=[int(scene["seed"])] * 62,
            options=[
                {
                    "state": np.asarray(
                        scene["initial_state"], dtype=np.float64
                    ),
                    "goal_state": np.asarray(
                        scene["goal_state"], dtype=np.float64
                    ),
                }
            ]
            * 62,
        )
        actual_initial = np.asarray(world.infos["state"])[:, -1].copy()
        initial_frame = np.asarray(world.infos["pixels"])[:, -1].copy()
        goal_frames = np.asarray(world.infos["goal"]).copy()
        if goal_frames.ndim == 5:
            goal_frames = goal_frames[:, -1]
        goal_state = np.asarray(scene["goal_state"], dtype=np.float64)
        frames = np.zeros((62, 6, 224, 224, 3), dtype=np.uint8)
        states = np.zeros((62, 6, 7), dtype=np.float64)
        step_states = np.zeros((62, 25, 7), dtype=np.float64)
        contacts = np.zeros((62, 25), dtype=np.int32)
        frames[:, 0] = initial_frame
        states[:, 0] = actual_initial
        ever = np.zeros(62, dtype=bool)
        first = np.full(62, -1, dtype=np.int32)
        for step in range(25):
            _, _, terminated, _, infos = world.envs.step(
                physical[scene_index, :, step]
            )
            terminated = np.asarray(terminated, dtype=bool)
            step_states[:, step] = np.asarray(infos["state"])[:, -1]
            contacts[:, step] = np.asarray(
                infos.get(
                    "n_contacts",
                    np.zeros(62, dtype=np.int32),
                )
            ).reshape(-1)
            first[(first < 0) & terminated] = step + 1
            ever |= terminated
            if (step + 1) % 5 == 0:
                macro = (step + 1) // 5
                states[:, macro] = step_states[:, step]
                frames[:, macro] = np.asarray(infos["pixels"])[:, -1]
        final = step_states[:, -1]
        position = np.linalg.norm(final[:, :4] - goal_state[:4], axis=1)
        angle = np.abs(final[:, 4] - goal_state[4])
        angle = np.minimum(angle, 2 * np.pi - angle)
        manual_endpoint = (position < 20.0) & (angle < np.pi / 9.0)
        evaluator_endpoint = np.asarray(
            [
                bool(
                    world.envs.envs[candidate]
                    .unwrapped.eval_state(
                        goal_state, final[candidate]
                    )[0]
                )
                for candidate in range(62)
            ],
            dtype=bool,
        )
        mismatch = np.flatnonzero(manual_endpoint != evaluator_endpoint)
        if len(mismatch):
            raise AssertionError(
                "manual endpoint predicate disagrees with official "
                f"evaluator: seed={args.planner_seed}, "
                f"scene={scene_index}, candidates={mismatch.tolist()}"
            )
        endpoint = evaluator_endpoint
        margin = np.maximum(position / 20.0, angle / (np.pi / 9.0))
        world.close()
        np.savez_compressed(
            guard_write(output_path),
            scene_index=np.int64(scene_index),
            scene_id=np.asarray(scene["scene_id"]),
            original_demo_id=np.int64(scene["original_demo_id"]),
            planner_seed=np.int64(args.planner_seed),
            initial_state=np.asarray(scene["initial_state"]),
            actual_initial_state=actual_initial,
            goal_state=goal_state,
            goal_frame=goal_frames[0],
            candidates_normalized=normalized[scene_index],
            actions_physical=physical[scene_index],
            states=states,
            step_states=step_states,
            frames=frames,
            contacts=contacts,
            endpoint_success=endpoint,
            manual_endpoint_success=manual_endpoint,
            evaluator_endpoint_success=evaluator_endpoint,
            ever_success=ever,
            first_success_step=first,
            margin=margin,
        )
        print(
            json.dumps(
                {
                    "seed": args.planner_seed,
                    "scene_index": scene_index,
                    "coverage": int(endpoint.any()),
                }
            ),
            flush=True,
        )
    metrics_path = (
        output_dir / f"chunk_{args.scene_start:03d}_{end:03d}_metrics.json"
    )
    if not metrics_path.exists():
        write_json_new(
            metrics_path,
            {
                "classification": "PHYSICAL_TRAJECTORY_CACHE",
                "planner_seed": args.planner_seed,
                "scene_start": args.scene_start,
                "scene_end": end,
                "completed_contexts": len(
                    list(output_dir.glob("context_*.npz"))
                ),
                "elapsed_seconds": time.perf_counter() - started,
            },
        )


if __name__ == "__main__":
    main()
