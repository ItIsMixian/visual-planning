"""Score top-1 and elite mean from one frozen NONE candidate pool."""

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

from control import BranchQuery, CANDIDATES, TOPK, write_json  # noqa: E402
from timing_runner import make_adapter  # noqa: E402


def initial_observation(scene: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    world = swm.World(
        "swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=50,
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
    pixel = np.asarray(world.infos["pixels"])[0, -1].copy()
    goal = np.asarray(world.infos["goal"])[0, -1].copy()
    state = np.asarray(world.infos["state"])[0, -1].copy()
    world.close()
    return pixel, state, goal


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=("native_lewm", "dino_wm", "jepa_wm"),
        required=True,
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-run", default="timing_test_NONE_v1")
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=100)
    parser.add_argument("--indices")
    parser.add_argument("--acceptance-indices", default="")
    args = parser.parse_args()
    scenes = json.loads(
        args.scene_manifest.read_text(encoding="utf-8")
    )["scenes"]
    source_dir = args.source_root / args.model / args.source_run
    args.output.mkdir(parents=True, exist_ok=True)
    acceptance = {
        int(value)
        for value in args.acceptance_indices.split(",")
        if value.strip()
    }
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
        started = time.perf_counter()
        output_path = args.output / f"scene_{scene_index:03d}.json"
        if output_path.exists():
            continue
        scene = scenes[scene_index]
        plan_path = source_dir / f"scene_{scene_index:03d}_plan_00.npz"
        result_path = source_dir / f"scene_{scene_index:03d}.json"
        plan = np.load(plan_path, allow_pickle=False)
        old = json.loads(result_path.read_text(encoding="utf-8"))
        candidates = np.asarray(
            plan["final_candidates"], dtype=np.float32
        )
        none_costs = np.asarray(plan["final_costs"], dtype=np.float64)
        if candidates.shape[0] != CANDIDATES:
            raise AssertionError("unexpected candidate count")
        if not np.array_equal(
            np.asarray(plan["elite_indices"]),
            np.argsort(none_costs, kind="stable")[:TOPK],
        ):
            raise AssertionError("stored elite indices disagree with costs")
        current_pixel, current_state, goal_pixel = initial_observation(scene)
        physical = adapter.to_physical(candidates)
        normalized = torch.as_tensor(
            candidates, dtype=torch.float32, device=adapter.device
        )
        branch = BranchQuery(scene)
        frames, states = branch.query(current_state, physical)
        with torch.inference_mode():
            first_costs = np.asarray(
                adapter.score(
                    current_pixel=current_pixel,
                    current_state=current_state,
                    goal_pixel=goal_pixel,
                    goal_state=np.asarray(
                        scene["goal_state"], dtype=np.float64
                    ),
                    normalized_actions=normalized,
                    physical_actions=physical,
                    branch={
                        "frame4": frames,
                        "state4": states,
                        "mode": "slot",
                    },
                ),
                dtype=np.float64,
            )
        none_top = np.argsort(none_costs, kind="stable")[:TOPK]
        first_top = np.argsort(first_costs, kind="stable")[:TOPK]
        none_mean = np.asarray(plan["normalized_mean"], dtype=np.float32)
        recomputed_none_mean = candidates[none_top].mean(axis=0)
        first_mean = candidates[first_top].mean(axis=0)
        sham_difference = None
        none_rescore = None
        if scene_index in acceptance:
            with torch.inference_mode():
                none_rescore = np.asarray(
                    adapter.score(
                        current_pixel=current_pixel,
                        current_state=current_state,
                        goal_pixel=goal_pixel,
                        goal_state=np.asarray(
                            scene["goal_state"], dtype=np.float64
                        ),
                        normalized_actions=normalized,
                        physical_actions=physical,
                        branch=None,
                    ),
                    dtype=np.float64,
                )
                sham_scores = np.asarray(
                    adapter.score(
                        current_pixel=current_pixel,
                        current_state=current_state,
                        goal_pixel=goal_pixel,
                        goal_state=np.asarray(
                            scene["goal_state"], dtype=np.float64
                        ),
                        normalized_actions=normalized,
                        physical_actions=physical,
                        branch={"mode": "sham"},
                    ),
                    dtype=np.float64,
                )
            sham_difference = float(
                np.max(np.abs(sham_scores - none_rescore))
            )
            old_none_selected = int(
                old["plans"][0]["best_sample_index"]
            )
            rescored_none_selected = int(np.argmin(none_rescore))
            old_none_elite = set(plan["elite_indices"].tolist())
            rescored_none_elite = set(
                np.argsort(none_rescore, kind="stable")[:TOPK].tolist()
            )
            old_cost_difference = float(
                np.max(np.abs(none_rescore - none_costs))
            )
            old_selection_equal = (
                old_none_selected == rescored_none_selected
            )
            old_elite_equal = old_none_elite == rescored_none_elite
        else:
            old_cost_difference = None
            old_selection_equal = None
            old_elite_equal = None
        payload = {
            "scene_index": scene_index,
            "scene_id": scene["scene_id"],
            "model": args.model,
            "source_run": str(plan_path),
            "old_NONE_success": bool(old["success"]),
            "old_NONE_success_step": old["success_step"],
            "candidate_count": CANDIDATES,
            "candidate_sha256": hashlib.sha256(
                np.ascontiguousarray(candidates).tobytes()
            ).hexdigest(),
            "none_top1": {
                "candidate_index": int(none_top[0]),
                "normalized": candidates[none_top[0]].tolist(),
                "physical": adapter.to_physical(
                    candidates[none_top[0] : none_top[0] + 1]
                )[0].tolist(),
                "cost": float(none_costs[none_top[0]]),
            },
            "none_mean": {
                "candidate_indices": none_top.tolist(),
                "normalized": none_mean.tolist(),
                "physical": adapter.to_physical(none_mean[None])[0].tolist(),
                "recomputed_from_pool": recomputed_none_mean.tolist(),
                "recompute_max_abs_error": float(
                    np.max(np.abs(none_mean - recomputed_none_mean))
                ),
            },
            "first_top1": {
                "candidate_index": int(first_top[0]),
                "normalized": candidates[first_top[0]].tolist(),
                "physical": adapter.to_physical(
                    candidates[first_top[0] : first_top[0] + 1]
                )[0].tolist(),
                "cost": float(first_costs[first_top[0]]),
            },
            "first_mean": {
                "candidate_indices": first_top.tolist(),
                "normalized": first_mean.tolist(),
                "physical": adapter.to_physical(first_mean[None])[0].tolist(),
            },
            "selection_changes": {
                "top1_changed": bool(none_top[0] != first_top[0]),
                "mean_elite_set_changed": bool(
                    set(none_top.tolist()) != set(first_top.tolist())
                ),
                "mean_action_max_abs_difference": float(
                    np.max(np.abs(none_mean - first_mean))
                ),
            },
            "score_diagnostics": {
                "sham_none_max_abs_difference": sham_difference,
                "none_rescore_old_cost_max_abs_difference": (
                    old_cost_difference
                ),
                "none_rescore_old_top1_equal": old_selection_equal,
                "none_rescore_old_elite_set_equal": old_elite_equal,
            },
            "branch_query_count": branch.query_count,
            "branch_reset_count": branch.reset_count,
            "branch_reset_max_state_error": branch.max_reset_state_error,
            "scoring_seconds": time.perf_counter() - started,
        }
        np.savez_compressed(
            args.output / f"scene_{scene_index:03d}_scores.npz",
            candidates=candidates,
            none_costs=none_costs,
            first_costs=first_costs,
        )
        if branch.world is not None:
            branch.world.close()
        write_json(output_path, payload)
        print(
            json.dumps(
                {
                    "scene_index": scene_index,
                    "top1_changed": payload["selection_changes"][
                        "top1_changed"
                    ],
                    "mean_changed": payload["selection_changes"][
                        "mean_elite_set_changed"
                    ],
                    "mean_recompute_error": payload["none_mean"][
                        "recompute_max_abs_error"
                    ],
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
