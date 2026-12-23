"""Evaluate the same Native N1/F1 action pair with one model's native scorer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

THIS = Path(__file__).resolve()
HISTORY_EXP = THIS.parents[1] / "pusht_history_intervention_v2"
sys.path.insert(0, str(HISTORY_EXP))
sys.path.insert(0, str(THIS.parents[1] / "wm_history_drift_causal_v1"))

from control import write_json  # noqa: E402
from timing_runner import make_adapter  # noqa: E402


def normalize_actions(adapter, model: str, physical: np.ndarray) -> np.ndarray:
    physical = np.asarray(physical, dtype=np.float32)
    if model == "native_lewm":
        return (
            (
                physical
                - adapter.action_mean.reshape(1, 1, 2)
            )
            / adapter.action_std.reshape(1, 1, 2)
        ).reshape(2, 5, 10)
    if model == "dino_wm":
        tensor = torch.as_tensor(physical, dtype=torch.float32)
        return (
            adapter.dino["preprocessor"]
            .normalize_actions(tensor)
            .detach()
            .cpu()
            .numpy()
            .reshape(2, 5, 10)
        )
    if model == "jepa_wm":
        return (
            (
                physical
                - adapter.action_mean.reshape(1, 1, 2)
            )
            / adapter.action_std.reshape(1, 1, 2)
        ).reshape(2, 5, 10)
    raise ValueError(model)


def preference(scores: np.ndarray) -> str:
    if abs(float(scores[0] - scores[1])) <= 1e-10:
        return "tie"
    return "A" if scores[0] < scores[1] else "B"


def evaluate_native(
    adapter,
    frames: np.ndarray,
    states: np.ndarray,
    goal_frame: np.ndarray,
    actions: torch.Tensor,
) -> dict[str, Any]:
    current = adapter.encode_pixels(
        np.repeat(frames[0, 0][None], 2, axis=0)
    )
    goal = adapter.encode_pixels(goal_frame[None])[0, 0]
    free = adapter.free_prefix(current, actions, 5)
    true = adapter.encode_pixels(
        frames.reshape(-1, *frames.shape[2:])
    ).reshape(2, 6, -1)
    free_scores = [
        ((free[:, timestep] - goal[None]) ** 2)
        .sum(dim=-1)
        .detach()
        .cpu()
        .numpy()
        for timestep in range(1, 6)
    ]
    true_scores = [
        ((true[:, timestep] - goal[None]) ** 2)
        .sum(dim=-1)
        .detach()
        .cpu()
        .numpy()
        for timestep in range(1, 6)
    ]
    prefix = free[:, :5].clone()
    prefix[:, 4] = true[:, 4]
    with torch.inference_mode():
        reset = adapter.model.predict(
            prefix[:, 2:5],
            adapter.model.action_encoder(actions[:, 2:5]),
        )[:, -1]
    reset_scores = (
        ((reset - goal[None]) ** 2)
        .sum(dim=-1)
        .detach()
        .cpu()
        .numpy()
    )
    return {
        "free_scores": free_scores,
        "true_scores": true_scores,
        "reset4_scores": reset_scores,
    }


def evaluate_dino(
    adapter,
    frames: np.ndarray,
    states: np.ndarray,
    goal_frame: np.ndarray,
    goal_state: np.ndarray,
    actions: torch.Tensor,
) -> dict[str, Any]:
    from dino_phycho_adapter import (
        combine_tokens,
        encode_observations,
        roll_from_prefix,
        score_latents,
    )

    initial = adapter.encode(
        frames[:, 0],
        states[:, 0],
        actions,
    )
    free = roll_from_prefix(adapter.model, initial, actions, 0)
    goal_proprio = np.concatenate(
        [goal_state[None, :2], goal_state[None, 5:7]], axis=1
    ).astype(np.float32)
    goal_obs = encode_observations(
        adapter.dino,
        goal_frame[None, None],
        goal_proprio[:, None],
    )
    goal_z = {
        "visual": goal_obs["visual"][:, None],
        "proprio": goal_obs["proprio"][:, None],
    }
    free_scores = []
    true_scores = []
    true_tokens = []
    for timestep in range(1, 6):
        free_scores.append(
            score_latents(
                adapter.model,
                free[:, : timestep + 1],
                goal_z,
            )
            .detach()
            .cpu()
            .numpy()
        )
        obs = encode_observations(
            adapter.dino,
            frames[:, timestep, None],
            np.concatenate(
                [
                    states[:, timestep, :2],
                    states[:, timestep, 5:7],
                ],
                axis=1,
            ).astype(np.float32)[:, None],
        )
        obs = {
            "visual": obs["visual"][:, None],
            "proprio": obs["proprio"][:, None],
        }
        token = combine_tokens(
            adapter.model,
            obs,
            actions[:, timestep - 1 : timestep],
        )
        true_tokens.append(token)
        true_scores.append(
            score_latents(adapter.model, token, goal_z)
            .detach()
            .cpu()
            .numpy()
        )
    prefix = free[:, :5].clone()
    prefix[:, 4] = true_tokens[3][:, 0]
    reset = roll_from_prefix(
        adapter.model, prefix, actions, 4
    )
    reset_scores = (
        score_latents(adapter.model, reset, goal_z)
        .detach()
        .cpu()
        .numpy()
    )
    return {
        "free_scores": free_scores,
        "true_scores": true_scores,
        "reset4_scores": reset_scores,
    }


def evaluate_jepa(
    adapter,
    frames: np.ndarray,
    states: np.ndarray,
    goal_frame: np.ndarray,
    goal_state: np.ndarray,
    actions: torch.Tensor,
) -> dict[str, Any]:
    from jepa_adapter import (
        encode_observation,
        roll_from_prefix,
        score_latents,
    )

    initial = encode_observation(adapter.jepa, frames[:, 0], states[:, 0])
    free = roll_from_prefix(adapter.jepa, initial, actions, 0)
    goal = encode_observation(
        adapter.jepa, goal_frame[None], goal_state[None]
    )
    free_scores = []
    true_scores = []
    true_tokens = []
    for timestep in range(1, 6):
        free_scores.append(
            score_latents(
                {
                    "visual": free["visual"][:, : timestep + 1],
                    "proprio": free["proprio"][:, : timestep + 1],
                },
                goal,
            )
            .detach()
            .cpu()
            .numpy()
        )
        token = encode_observation(
            adapter.jepa,
            frames[:, timestep],
            states[:, timestep],
        )
        true_tokens.append(token)
        true_scores.append(
            score_latents(token, goal).detach().cpu().numpy()
        )
    prefix = {
        "visual": free["visual"][:, :5].clone(),
        "proprio": free["proprio"][:, :5].clone(),
    }
    prefix["visual"][:, 4] = true_tokens[3]["visual"][:, 0]
    prefix["proprio"][:, 4] = true_tokens[3]["proprio"][:, 0]
    reset = roll_from_prefix(adapter.jepa, prefix, actions, 4)
    reset_scores = (
        score_latents(reset, goal).detach().cpu().numpy()
    )
    return {
        "free_scores": free_scores,
        "true_scores": true_scores,
        "reset4_scores": reset_scores,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=("native_lewm", "dino_wm", "jepa_wm"),
        required=True,
    )
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=100)
    parser.add_argument("--indices")
    args = parser.parse_args()
    pairs = json.loads(
        (args.pair_root / "pairs.json").read_text(encoding="utf-8")
    )["records"]
    actions_physical = np.load(
        args.pair_root / "action_pairs.npz"
    )["actions"]
    scenes = json.loads(
        args.scene_manifest.read_text(encoding="utf-8")
    )["scenes"]
    indices = (
        [
            int(value)
            for value in args.indices.split(",")
            if value.strip()
        ]
        if args.indices
        else list(range(args.start, min(args.end, len(pairs))))
    )
    args.output.mkdir(parents=True, exist_ok=True)
    adapter = make_adapter(args.model)
    for pair_index in indices:
        output_path = args.output / f"pair_{pair_index:03d}.json"
        if output_path.exists():
            continue
        pair = pairs[pair_index]
        with np.load(
            args.pair_root / f"pair_{pair_index:03d}.npz"
        ) as trajectory:
            frames = np.stack(
                [
                    np.asarray(trajectory["A_frames"], dtype=np.uint8),
                    np.asarray(trajectory["B_frames"], dtype=np.uint8),
                ]
            )
            states = np.stack(
                [
                    np.asarray(trajectory["A_states"], dtype=np.float64),
                    np.asarray(trajectory["B_states"], dtype=np.float64),
                ]
            )
            goal_frame = np.asarray(
                trajectory["goal_frame"], dtype=np.uint8
            )
        scene = scenes[int(pair["scene_index"])]
        goal_state = np.asarray(scene["goal_state"], dtype=np.float64)
        normalized_np = normalize_actions(
            adapter,
            args.model,
            np.asarray(actions_physical[pair_index], dtype=np.float32),
        )
        normalized = torch.as_tensor(
            normalized_np,
            dtype=torch.float32,
            device=adapter.device,
        )
        with torch.inference_mode():
            if args.model == "native_lewm":
                result = evaluate_native(
                    adapter, frames, states, goal_frame, normalized
                )
            elif args.model == "dino_wm":
                result = evaluate_dino(
                    adapter,
                    frames,
                    states,
                    goal_frame,
                    goal_state,
                    normalized,
                )
            else:
                result = evaluate_jepa(
                    adapter,
                    frames,
                    states,
                    goal_frame,
                    goal_state,
                    normalized,
                )
        payload = {
            **pair,
            "model": args.model,
            "timeline": {},
            "FREE": preference(result["free_scores"][-1]),
            "RESET4": preference(result["reset4_scores"]),
            "TRUE_END": preference(result["true_scores"][-1]),
            "free_final_scores": result["free_scores"][-1].tolist(),
            "reset4_scores": result["reset4_scores"].tolist(),
            "true_end_scores": result["true_scores"][-1].tolist(),
        }
        for k in range(5):
            free = result["free_scores"][k]
            true = result["true_scores"][k]
            free_advantage = float(free[0] - free[1])
            true_advantage = float(true[0] - true[1])
            payload["timeline"][f"k{k+1}"] = {
                "physical_step": 5 * (k + 1),
                "free_scores": free.tolist(),
                "true_scores": true.tolist(),
                "free_b_minus_a_advantage": free_advantage,
                "true_b_minus_a_advantage": true_advantage,
                "relative_bias": free_advantage - true_advantage,
                "A_cost_error": float(free[0] - true[0]),
                "B_cost_error": float(free[1] - true[1]),
                "free_preference": preference(free),
                "true_preference": preference(true),
            }
        write_json(output_path, payload)
        print(
            json.dumps(
                {
                    "pair_index": pair_index,
                    "FREE": payload["FREE"],
                    "RESET4": payload["RESET4"],
                    "TRUE_END": payload["TRUE_END"],
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
