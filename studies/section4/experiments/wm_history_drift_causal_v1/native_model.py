"""Replay Native confirmation candidates and score same-model P/E."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
import yaml
from torchvision.transforms import v2 as transforms

import stable_pretraining as spt
import stable_worldmodel as swm

from common import (
    LEWM_ROOT,
    REPORT_ROOT,
    RUN_ROOT,
    ensure_dir,
    guard_read,
    guard_write,
    sha256,
    write_json_new,
)


POLICY = LEWM_ROOT / "configs/frozen/lewm_pusht_unused33_native_i15_v1.yaml"
CHECKPOINT = LEWM_ROOT / "checkpoints/quentinll_lewm-pusht"


def load_model(device):
    config = json.loads(
        guard_read(CHECKPOINT / "config.json").read_text(encoding="utf-8")
    )
    model = hydra.utils.instantiate(config)
    model.load_state_dict(
        torch.load(
            guard_read(CHECKPOINT / "weights.pt"),
            map_location="cpu",
            weights_only=False,
        ),
        strict=True,
    )
    return model.to(device).eval().requires_grad_(False)


def image_transform():
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=224),
        ]
    )


def process_frames(pixels, device, image_tf):
    tensor = torch.as_tensor(np.asarray(pixels), device=device)
    return image_tf(tensor.permute(0, 3, 1, 2))


def rank_metrics(scores, success, margin):
    order = np.argsort(scores, kind="stable")
    selected = int(order[0])
    viable = np.flatnonzero(success)
    best_success = (
        int(viable[np.argmin(scores[viable])]) if len(viable) else -1
    )
    best_rank = (
        1 + int(np.sum(scores < scores[best_success]))
        if len(viable)
        else None
    )
    return {
        "selected_index": selected,
        "selected_success": int(success[selected]),
        "best_success_rank": best_rank,
        "coverage": int(success.any()),
        "margin_regret": float(
            margin[selected] - margin.min()
        ),
        "selected_minus_best_success_score": (
            float(scores[selected] - scores[best_success])
            if len(viable)
            else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--planner-seed", type=int, default=42)
    parser.add_argument("--candidate-dir", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    candidate_run = (
        args.candidate_dir
        if args.candidate_dir is not None
        else (
            RUN_ROOT
            / "shared/confirm_candidates"
            / f"seed{args.planner_seed}"
        )
    )
    run_dir = RUN_ROOT / "confirm_scoring" / args.run_id
    ensure_dir(run_dir)
    if any(run_dir.iterdir()):
        raise FileExistsError(run_dir)
    context_dir = ensure_dir(run_dir / "contexts")
    scenes = json.loads(
        guard_read(REPORT_ROOT / "confirm_manifest.json").read_text(
            encoding="utf-8"
        )
    )["scenes"]
    config = yaml.safe_load(guard_read(POLICY).read_text(encoding="utf-8"))
    action_mean = np.asarray(
        config["action_scaler"]["mean"], dtype=np.float32
    )
    action_scale = np.asarray(
        config["action_scaler"]["scale"], dtype=np.float32
    )
    with np.load(
        guard_read(candidate_run / "initial_candidates.npz"),
        allow_pickle=False,
    ) as payload:
        normalized = np.asarray(payload["candidates"], dtype=np.float32)
    if normalized.ndim != 4 or normalized.shape[0] != len(scenes):
        raise AssertionError(normalized.shape)
    candidate_count = int(normalized.shape[1])
    if normalized.shape[2:] != (5, 10):
        raise AssertionError(normalized.shape)
    device = torch.device("cuda")
    model = load_model(device)
    image_tf = image_transform()
    rows = []
    state_rows = []
    end = len(scenes) if args.end is None else args.end
    for scene_index in range(args.start, end):
        scene = scenes[scene_index]
        candidates = normalized[scene_index]
        physical = (
            candidates.reshape(-1, 2) * action_scale + action_mean
        ).reshape(candidate_count, 25, 2)
        world = swm.World(
            "swm/PushT-v1",
            num_envs=candidate_count,
            image_shape=(224, 224),
            max_episode_steps=50,
        )
        world.reset(
            seed=[int(scene["seed"])] * candidate_count,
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
            * candidate_count,
        )
        initial = np.asarray(world.infos["pixels"])[:, -1].copy()
        goal = np.asarray(world.infos["goal"]).copy()
        if goal.ndim == 5:
            goal = goal[:, -1]
        ever = np.zeros(candidate_count, dtype=bool)
        first = np.full(candidate_count, -1, dtype=np.int32)
        final = np.zeros((candidate_count, 7), dtype=np.float64)
        macro_states = np.zeros(
            (candidate_count, 6, 7), dtype=np.float64
        )
        macro_frames = np.zeros(
            (candidate_count, 6, 224, 224, 3), dtype=np.uint8
        )
        macro_states[:, 0] = np.asarray(
            scene["initial_state"], dtype=np.float64
        )
        macro_frames[:, 0] = initial
        for step in range(25):
            _, _, terminated, _, infos = world.envs.step(physical[:, step])
            final = np.asarray(infos["state"])[:, -1].copy()
            if (step + 1) % 5 == 0:
                macro_states[:, (step + 1) // 5] = final
                macro_frames[:, (step + 1) // 5] = np.asarray(
                    infos["pixels"]
                )[:, -1]
            terminated = np.asarray(terminated, dtype=bool)
            first[(first < 0) & terminated] = step + 1
            ever |= terminated
        endpoint_frame = np.asarray(world.infos["pixels"])[:, -1].copy()
        goal_state = np.asarray(scene["goal_state"], dtype=np.float64)
        evaluator_success = np.asarray(
            [
                bool(
                    world.envs.envs[candidate]
                    .unwrapped.eval_state(goal_state, final[candidate])[0]
                )
                for candidate in range(candidate_count)
            ],
            dtype=bool,
        )
        world.close()

        initial_t = process_frames(initial, device, image_tf)[:, None]
        goal_t = process_frames(goal, device, image_tf)[:, None]
        endpoint_t = process_frames(endpoint_frame, device, image_tf)[:, None]
        action_t = torch.as_tensor(candidates, device=device)
        with torch.inference_mode():
            goal_emb = model.encode({"pixels": goal_t})["emb"][:, 0]
            predicted_info = model.rollout(
                {"pixels": initial_t[:, None]},
                action_t[:, None],
            )
            predicted_trajectory = predicted_info["predicted_emb"][
                :, 0
            ]
            predicted = predicted_trajectory[:, -1]
            endpoint_emb = model.encode({"pixels": endpoint_t})["emb"][:, 0]
            p_scores = ((predicted - goal_emb) ** 2).sum(-1).cpu().numpy()
            e_scores = (
                (endpoint_emb - goal_emb) ** 2
            ).sum(-1).cpu().numpy()
            macro_embeddings = torch.stack(
                [
                    model.encode(
                        {
                            "pixels": process_frames(
                                macro_frames[:, index],
                                device,
                                image_tf,
                            )[:, None]
                        }
                    )["emb"][:, 0]
                    for index in range(6)
                ],
                dim=1,
            )
        position = np.linalg.norm(final[:, :4] - goal_state[:4], axis=1)
        angle_difference = final[:, 4] - goal_state[4]
        angle = np.abs(
            np.mod(angle_difference + np.pi, 2 * np.pi) - np.pi
        )
        manual_success = (position < 20.0) & (angle < np.pi / 9.0)
        if not np.array_equal(manual_success, evaluator_success):
            mismatch = np.flatnonzero(manual_success != evaluator_success)
            raise AssertionError(
                "official evaluator and decomposed predicate disagree for "
                f"scene {scene_index}: candidates {mismatch.tolist()}"
            )
        endpoint = evaluator_success
        margin = np.maximum(position / 20.0, angle / (np.pi / 9.0))
        rows.append(
            {
                "scene_index": scene_index,
                "scene_id": scene["scene_id"],
                "original_demo_id": int(scene["original_demo_id"]),
                "coverage": int(endpoint.any()),
                "native_P_selected_success": rank_metrics(
                    p_scores, endpoint, margin
                )["selected_success"],
                "native_E_selected_success": rank_metrics(
                    e_scores, endpoint, margin
                )["selected_success"],
                "native_P_best_success_rank": rank_metrics(
                    p_scores, endpoint, margin
                )["best_success_rank"],
                "native_E_best_success_rank": rank_metrics(
                    e_scores, endpoint, margin
                )["best_success_rank"],
            }
        )
        np.savez_compressed(
            guard_write(context_dir / f"context_{scene_index:03d}.npz"),
            predicted_embedding=predicted.cpu().numpy(),
            predicted_trajectory=predicted_trajectory.cpu().numpy(),
            endpoint_embedding=endpoint_emb.cpu().numpy(),
            macro_embeddings=macro_embeddings.cpu().numpy(),
            goal_embedding=goal_emb[0].cpu().numpy(),
            P_score=p_scores,
            E_score=e_scores,
            endpoint_success=endpoint,
            ever_success=ever,
            final_states=final,
            macro_states=macro_states,
            margin=margin,
        )
        for candidate_index in range(candidate_count):
            state_rows.append(
                {
                    "scene_index": scene_index,
                    "candidate_index": candidate_index,
                    "native_P_score": float(p_scores[candidate_index]),
                    "native_E_score": float(e_scores[candidate_index]),
                    "endpoint_success": int(endpoint[candidate_index]),
                    "ever_success": int(ever[candidate_index]),
                    "first_success_step": int(first[candidate_index]),
                    "position_error_px": float(position[candidate_index]),
                    "angle_error_rad": float(angle[candidate_index]),
                    "final_state": final[candidate_index].tolist(),
                }
            )
        print(
            json.dumps(
                {
                    "scene_index": scene_index,
                    "coverage": int(endpoint.any()),
                    "P": rows[-1]["native_P_selected_success"],
                    "E": rows[-1]["native_E_selected_success"],
                }
            ),
            flush=True,
        )
    pd.DataFrame(rows).to_csv(
        guard_write(run_dir / "per_scene.csv"), index=False
    )
    pd.DataFrame(state_rows).to_parquet(
        guard_write(run_dir / "candidate_truth.parquet"), index=False
    )
    summary = {
        "classification": "CONFIRM_NATIVE_PE",
        "scene_count": len(rows),
        "scene_start": args.start,
        "scene_end": end,
        "P_top1": int(
            sum(row["native_P_selected_success"] for row in rows)
        ),
        "E_top1": int(
            sum(row["native_E_selected_success"] for row in rows)
        ),
        "coverage": int(sum(row["coverage"] for row in rows)),
        "checkpoint_sha256": sha256(CHECKPOINT / "weights.pt"),
    }
    write_json_new(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
