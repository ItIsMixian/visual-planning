"""Freeze Native N1/F1 actions and replay true t=1..5 observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

import stable_worldmodel as swm

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))
sys.path.insert(0, str(THIS.parents[1] / "pusht_history_intervention_v2"))

from replay_contact_pairs import nearest_block_contact  # noqa: E402


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def replay(
    scene: dict[str, Any],
    actions: np.ndarray,
    *,
    continue_after_success: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    world = swm.World(
        "swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=50,
    )
    initial = np.asarray(scene["initial_state"], dtype=np.float64)
    goal = np.asarray(scene["goal_state"], dtype=np.float64)
    world.reset(
        seed=[int(scene["seed"])],
        options=[{"state": initial, "goal_state": goal}],
    )
    env = world.envs.envs[0].unwrapped
    current = np.asarray(env._get_obs(), dtype=np.float64)
    initial_frame = np.asarray(env._render_frame("rgb_array"), dtype=np.uint8)
    goal_frame = np.asarray(world.infos["goal"])[0, -1].copy()
    frames = [initial_frame]
    states = [current.copy()]
    contact_steps = []
    first_contact_step = None
    first_contact_side = None
    success = False
    success_step = None
    first_success_state = None
    for step, action in enumerate(np.asarray(actions, dtype=np.float32)[:25]):
        _, _, terminated, _, infos = world.envs.step(action[None])
        current = np.asarray(infos["state"])[0, -1].copy()
        count = int(np.asarray(infos["n_contacts"]).reshape(-1)[0])
        if count > 0:
            contact_steps.append(step + 1)
            if first_contact_step is None:
                contact = nearest_block_contact(env)
                first_contact_step = step + 1
                first_contact_side = contact["side"]
        if (step + 1) % 5 == 0:
            frames.append(
                np.asarray(infos["pixels"])[0, -1].copy()
            )
            states.append(current.copy())
        if bool(np.asarray(terminated).reshape(-1)[0]):
            if not success:
                success = True
                success_step = step + 1
                first_success_state = current.copy()
            if not continue_after_success:
                while len(frames) < 6:
                    frames.append(frames[-1].copy())
                    states.append(states[-1].copy())
                break
    if len(frames) < 6:
        # Early terminal before 25: repeat the terminal observation for the
        # unavailable model-time alignment slots.
        while len(frames) < 6:
            frames.append(frames[-1].copy())
            states.append(states[-1].copy())
    endpoint_eval, _ = env.eval_state(goal, current)
    success = bool(success or endpoint_eval)
    stop_state = (
        first_success_state
        if first_success_state is not None
        else current
    )
    position = float(np.linalg.norm(goal[:4] - stop_state[:4]))
    angle = float(
        abs(((goal[4] - stop_state[4] + np.pi) % (2 * np.pi)) - np.pi)
    )
    position_25 = float(np.linalg.norm(goal[:4] - current[:4]))
    angle_25 = float(
        abs(((goal[4] - current[4] + np.pi) % (2 * np.pi)) - np.pi)
    )
    world.close()
    payload = {
        "success": success,
        "success_step": success_step,
        "position_error": position,
        "angle_error": angle,
        "position_error_at_25": position_25,
        "angle_error_at_25": angle_25,
        "first_contact_step": first_contact_step,
        "first_contact_side": first_contact_side,
        "contact_duration_steps": len(contact_steps),
    }
    arrays = {
        "frames": np.stack(frames),
        "states": np.stack(states),
        "goal_frame": goal_frame,
    }
    return payload, arrays


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-root", type=Path, required=True)
    parser.add_argument("--execution-root", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=100)
    parser.add_argument("--continue-after-success", action="store_true")
    args = parser.parse_args()
    scenes = json.loads(
        args.scene_manifest.read_text(encoding="utf-8")
    )["scenes"]
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    actions_all = []
    counts = {
        "both_success": 0,
        "break": 0,
        "fix": 0,
        "both_fail": 0,
    }
    same_candidate = 0
    different_same_prefix = 0
    different_same_outcome = 0
    for scene_index in range(args.start, min(args.end, len(scenes))):
        scene = scenes[scene_index]
        score = json.loads(
            (
                args.score_root / f"scene_{scene_index:03d}.json"
            ).read_text(encoding="utf-8")
        )
        execution = json.loads(
            (
                args.execution_root / f"scene_{scene_index:03d}.json"
            ).read_text(encoding="utf-8")
        )
        action_a = np.asarray(
            score["none_top1"]["physical"], dtype=np.float32
        )
        action_b = np.asarray(
            score["first_top1"]["physical"], dtype=np.float32
        )
        stored_scores = np.load(
            args.score_root / f"scene_{scene_index:03d}_scores.npz"
        )
        candidate_a = int(score["none_top1"]["candidate_index"])
        candidate_b = int(score["first_top1"]["candidate_index"])
        old_none_pair_scores = np.asarray(
            stored_scores["none_costs"][[candidate_a, candidate_b]],
            dtype=np.float64,
        )
        old_first_pair_scores = np.asarray(
            stored_scores["first_costs"][[candidate_a, candidate_b]],
            dtype=np.float64,
        )
        old_free_preference = (
            "tie"
            if abs(
                old_none_pair_scores[0] - old_none_pair_scores[1]
            )
            <= 1e-10
            else "A"
            if old_none_pair_scores[0] < old_none_pair_scores[1]
            else "B"
        )
        old_reset_preference = (
            "tie"
            if abs(
                old_first_pair_scores[0] - old_first_pair_scores[1]
            )
            <= 1e-10
            else "A"
            if old_first_pair_scores[0] < old_first_pair_scores[1]
            else "B"
        )
        result_a, arrays_a = replay(
            scene,
            action_a,
            continue_after_success=args.continue_after_success,
        )
        result_b, arrays_b = replay(
            scene,
            action_b,
            continue_after_success=args.continue_after_success,
        )
        if result_a["success"] != execution["groups"]["N1"][
            "first_segment_success"
        ]:
            raise AssertionError(
                f"scene {scene_index}: N1 truth replay mismatch"
            )
        if result_b["success"] != execution["groups"]["F1"][
            "first_segment_success"
        ]:
            raise AssertionError(
                f"scene {scene_index}: F1 truth replay mismatch"
            )
        if result_a["success"] and result_b["success"]:
            outcome = "both_success"
        elif result_b["success"]:
            outcome = "fix"
        elif result_a["success"]:
            outcome = "break"
        else:
            outcome = "both_fail"
        counts[outcome] += 1
        prefix_equal = bool(
            np.max(np.abs(action_a - action_b)) == 0
        )
        if not score["selection_changes"]["top1_changed"]:
            same_candidate += 1
        if (
            score["selection_changes"]["top1_changed"]
            and prefix_equal
        ):
            different_same_prefix += 1
        if (
            score["selection_changes"]["top1_changed"]
            and result_a["success"] == result_b["success"]
        ):
            different_same_outcome += 1
        pair_id = f"first25_{scene_index:03d}"
        actions_all.append(np.stack([action_a, action_b]))
        record = {
            "pair_index": scene_index,
            "pair_id": pair_id,
            "scene_index": scene_index,
            "scene_id": scene["scene_id"],
            "outcome": outcome,
            "better": (
                "A"
                if result_a["success"] and not result_b["success"]
                else "B"
                if result_b["success"] and not result_a["success"]
                else "tie"
            ),
            "A_candidate_index": score["none_top1"]["candidate_index"],
            "B_candidate_index": score["first_top1"]["candidate_index"],
            "selected_same_candidate": not score["selection_changes"][
                "top1_changed"
            ],
            "old_FREE_pair_scores": old_none_pair_scores.tolist(),
            "old_RESET4_pair_scores": old_first_pair_scores.tolist(),
            "old_FREE_preference": old_free_preference,
            "old_RESET4_preference": old_reset_preference,
            "different_candidate_same_prefix": (
                score["selection_changes"]["top1_changed"]
                and prefix_equal
            ),
            "different_prefix_same_outcome": (
                score["selection_changes"]["top1_changed"]
                and not prefix_equal
                and result_a["success"] == result_b["success"]
            ),
            "A_action_sha256": hashlib.sha256(
                np.ascontiguousarray(action_a).tobytes()
            ).hexdigest(),
            "B_action_sha256": hashlib.sha256(
                np.ascontiguousarray(action_b).tobytes()
            ).hexdigest(),
            "A": result_a,
            "B": result_b,
        }
        np.savez_compressed(
            args.output / f"pair_{scene_index:03d}.npz",
            A_frames=arrays_a["frames"],
            A_states=arrays_a["states"],
            B_frames=arrays_b["frames"],
            B_states=arrays_b["states"],
            goal_frame=arrays_a["goal_frame"],
        )
        records.append(record)
    write_json(
        args.output / "pairs.json",
        {
            "classification": "NATIVE_N1_F1_FIRST25_PAIRS",
            "pair_count": len(records),
            "continue_after_success_for_scoring_diagnostics": bool(
                args.continue_after_success
            ),
            "outcome_counts": counts,
            "first_segment_successes": {
                "A": sum(record["A"]["success"] for record in records),
                "B": sum(record["B"]["success"] for record in records),
            },
            "same_candidate": same_candidate,
            "different_candidate_same_prefix": different_same_prefix,
            "different_prefix_same_outcome": different_same_outcome,
            "records": records,
        },
    )
    np.savez_compressed(
        args.output / "action_pairs.npz",
        actions=np.asarray(actions_all, dtype=np.float32),
    )
    print(
        json.dumps(
            {
                "pairs": len(records),
                "outcomes": counts,
                "A_B_success": [
                    sum(record["A"]["success"] for record in records),
                    sum(record["B"]["success"] for record in records),
                ],
                "same_candidate": same_candidate,
                "different_same_prefix": different_same_prefix,
                "different_same_outcome": different_same_outcome,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
