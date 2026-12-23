"""Execute deduplicated N1/NM/F1/FM choices with each model's native handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import stable_worldmodel as swm

THIS = Path(__file__).resolve()
HISTORY_EXP = THIS.parents[1] / "pusht_history_intervention_v2"
sys.path.insert(0, str(HISTORY_EXP))
sys.path.insert(0, str(THIS.parents[1] / "wm_history_drift_causal_v1"))

from control import (  # noqa: E402
    ENV_BUDGET,
    EXECUTION_PREFIX,
    PLANNER_SEED,
    cem_plan,
    state_errors,
)
from timing_runner import make_adapter  # noqa: E402


GROUPS = {
    "N1": ("none_top1", "normalized"),
    "NM": ("none_mean", "normalized"),
    "F1": ("first_top1", "normalized"),
    "FM": ("first_mean", "normalized"),
}


def action_sha256(action: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(action, dtype=np.float32).tobytes()
    ).hexdigest()


def unique_groups(
    groups: dict[str, np.ndarray],
    tolerance: float = 1e-6,
) -> tuple[list[np.ndarray], dict[str, int]]:
    actions = []
    mapping = {}
    for name, action in groups.items():
        for index, existing in enumerate(actions):
            if np.max(np.abs(action - existing)) <= tolerance:
                mapping[name] = index
                break
        else:
            mapping[name] = len(actions)
            actions.append(np.asarray(action, dtype=np.float32))
    return actions, mapping


def replay_old_episode(source_path: Path) -> dict[str, Any]:
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    return {
        "normalized_action_sha256": "old_episode",
        "first_segment_success": bool(
            payload["success_step"] is not None
            and payload["success_step"] <= EXECUTION_PREFIX
        ),
        "first_segment_success_step": (
            payload["success_step"]
            if payload["success_step"] is not None
            and payload["success_step"] <= EXECUTION_PREFIX
            else None
        ),
        "full_success": bool(payload["success"]),
        "success_step": payload["success_step"],
        "environment_steps": payload["environment_steps"],
        "executed_actions": payload["executed_actions"],
        "execution_source": str(source_path),
    }


def execute_action(
    *,
    scene: dict[str, Any],
    scene_index: int,
    normalized_action: np.ndarray,
    adapter,
) -> dict[str, Any]:
    started = time.perf_counter()
    world = swm.World(
        "swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=ENV_BUDGET,
    )
    world.reset(
        seed=[int(scene["seed"])],
        options=[
            {
                "state": np.asarray(
                    scene["initial_state"], dtype=np.float64
                ),
                "goal_state": np.asarray(
                    scene["goal_state"], dtype=np.float64
                ),
            }
        ],
    )
    goal_pixel = np.asarray(world.infos["goal"])[0, -1].copy()
    current_state = np.asarray(world.infos["state"])[0, -1].copy()
    current_pixel = np.asarray(world.infos["pixels"])[0, -1].copy()
    prefix = adapter.to_physical(normalized_action[None])[0]
    executed = []
    success = False
    success_step = None
    first_segment_success = False
    first_segment_success_step = None
    for step, action in enumerate(prefix[:EXECUTION_PREFIX]):
        _, _, terminated, _, infos = world.envs.step(
            np.asarray(action, dtype=np.float32)[None]
        )
        executed.append(np.asarray(action, dtype=np.float64))
        current_state = np.asarray(infos["state"])[0, -1].copy()
        current_pixel = np.asarray(infos["pixels"])[0, -1].copy()
        if bool(np.asarray(terminated).reshape(-1)[0]):
            success = True
            success_step = step + 1
            first_segment_success = True
            first_segment_success_step = success_step
            break
    if not success and len(executed) < ENV_BUDGET:
        def score_fn(candidates: torch.Tensor) -> np.ndarray:
            normalized = candidates.detach().cpu().numpy()
            return adapter.score(
                current_pixel=current_pixel,
                current_state=current_state,
                goal_pixel=goal_pixel,
                goal_state=np.asarray(
                    scene["goal_state"], dtype=np.float64
                ),
                normalized_actions=candidates,
                physical_actions=adapter.to_physical(normalized),
                branch=None,
            )

        plan = cem_plan(
            score_fn=score_fn,
            device=adapter.device,
            seed=(
                PLANNER_SEED + scene_index * 1009 + 100003
            ),
        )
        second_prefix = adapter.to_physical(
            plan["normalized_actions"][None]
        )[0]
        for action in second_prefix:
            if len(executed) >= ENV_BUDGET:
                break
            _, _, terminated, _, infos = world.envs.step(
                np.asarray(action, dtype=np.float32)[None]
            )
            executed.append(np.asarray(action, dtype=np.float64))
            current_state = np.asarray(infos["state"])[0, -1].copy()
            current_pixel = np.asarray(infos["pixels"])[0, -1].copy()
            if bool(np.asarray(terminated).reshape(-1)[0]):
                success = True
                success_step = len(executed)
                break
    goal = np.asarray(scene["goal_state"], dtype=np.float64)
    endpoint_success, _ = world.envs.envs[0].unwrapped.eval_state(
        goal, current_state
    )
    position, angle = state_errors(goal, current_state)
    world.close()
    return {
        "normalized_action_sha256": action_sha256(normalized_action),
        "first_segment_success": first_segment_success,
        "first_segment_success_step": first_segment_success_step,
        "full_success": bool(success or endpoint_success),
        "success_step": success_step,
        "environment_steps": len(executed),
        "executed_actions": np.asarray(executed).tolist(),
        "position_error": position,
        "angle_error": angle,
        "elapsed_seconds": time.perf_counter() - started,
        "execution_source": "new_replay",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=("native_lewm", "dino_wm", "jepa_wm"),
        required=True,
    )
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--score-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-run", default="timing_test_NONE_v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=100)
    parser.add_argument("--indices")
    args = parser.parse_args()
    scenes = json.loads(
        args.scene_manifest.read_text(encoding="utf-8")
    )["scenes"]
    source_dir = args.source_root / args.model / args.source_run
    args.output.mkdir(parents=True, exist_ok=True)
    adapter = make_adapter(args.model)
    indices = (
        [
            int(value)
            for value in args.indices.split(",")
            if value.strip()
        ]
        if args.indices
        else list(range(args.start, min(args.end, len(scenes))))
    )
    for scene_index in indices:
        output_path = args.output / f"scene_{scene_index:03d}.json"
        if output_path.exists():
            continue
        scene = scenes[scene_index]
        score_payload = json.loads(
            (
                args.score_root / f"scene_{scene_index:03d}.json"
            ).read_text(encoding="utf-8")
        )
        group_actions = {
            name: np.asarray(
                score_payload[section][field], dtype=np.float32
            )
            for name, (section, field) in GROUPS.items()
        }
        unique, mapping = unique_groups(group_actions)
        evaluations = []
        none_mean = group_actions["NM"]
        for action in unique:
            if np.max(np.abs(action - none_mean)) <= 1e-6:
                result = replay_old_episode(
                    source_dir / f"scene_{scene_index:03d}.json"
                )
            else:
                result = execute_action(
                    scene=scene,
                    scene_index=scene_index,
                    normalized_action=action,
                    adapter=adapter,
                )
            evaluations.append(result)
        group_results = {
            name: {
                "action_index": mapping[name],
                **evaluations[mapping[name]],
            }
            for name in GROUPS
        }
        payload = {
            "scene_index": scene_index,
            "scene_id": scene["scene_id"],
            "model": args.model,
            "unique_action_count": len(unique),
            "groups": group_results,
            "selection": {
                "N1_F1_same_candidate": (
                    score_payload["none_top1"]["candidate_index"]
                    == score_payload["first_top1"]["candidate_index"]
                ),
            },
        }
        output_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "scene_index": scene_index,
                    "success": {
                        name: group_results[name]["full_success"]
                        for name in GROUPS
                    },
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
