#!/usr/bin/env python3
"""Generate natural and artificial candidate pools for successful parents."""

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
    OGBENCH_SCRIPTS,
    OGBENCH_VENDOR,
    RUN_ROOT,
    SAGE_ROOT,
    ensure_dir,
    guarded_write,
    sha256,
    write_json,
)


sys.path[:0] = [
    str(OGBENCH_SCRIPTS),
    str(SAGE_ROOT),
    str(OGBENCH_VENDOR),
]
import ogbench  # noqa: F401,E402
from evaluate_cube_double_basecem_pilot import (  # noqa: E402
    compute_action_stats,
    make_model,
    transform_pixels,
)
from sage.eval.cube import (  # noqa: E402
    FixedScaler,
    GaussianCEM,
    image_transform,
)


class RecordingGaussianCEM(GaussianCEM):
    def __init__(self, model, *, candidates, rounds, elites, seed, score_batch_size):
        super().__init__(
            model,
            candidates=candidates,
            rounds=rounds,
            elites=elites,
            seed=seed,
            score_batch_size=score_batch_size,
        )
        self.recorded_candidates = None
        self.recorded_costs = None
        self.recorded_mean = None

    @torch.no_grad()
    def solve(self, info, init_action=None):
        if init_action is not None:
            raise ValueError("GaussianCEM forbids warm starts")
        batch = len(next(iter(info.values())))
        mean = torch.zeros(
            batch,
            self.horizon,
            self._action_dim,
            device=self.model.device,
            dtype=self.model.dtype,
        )
        std = torch.ones_like(mean)
        values = None
        candidates = None
        costs = None
        for _ in range(self.rounds):
            candidates = torch.randn(
                batch,
                self.candidates,
                self.horizon,
                self._action_dim,
                generator=self.generator,
                device=self.model.device,
                dtype=self.model.dtype,
            )
            candidates = candidates * std[:, None] + mean[:, None]
            candidates[:, 0] = mean
            costs = self._score(info, candidates)
            mean, std, values = self._fit(candidates, costs, self.elites)
        self.recorded_candidates = candidates.detach().float().cpu()
        self.recorded_costs = costs.detach().float().cpu()
        self.recorded_mean = mean.detach().float().cpu()
        return {
            "actions": mean.detach().cpu(),
            "costs": values.mean(1).detach().cpu().tolist(),
        }


def cache_action_space(env):
    cls = env.unwrapped.__class__
    if getattr(cls, "_c_line_candidate_cached", False):
        return env
    original = cls.action_space

    def cached(self):
        if not hasattr(self, "_c_line_candidate_box"):
            self._c_line_candidate_box = original.fget(self)
        return self._c_line_candidate_box

    cls.action_space = property(cached)
    cls._c_line_candidate_cached = True
    return env


def make_env():
    return cache_action_space(gym.make("cube-double-v0"))


def non_identity_order(actions: np.ndarray) -> np.ndarray | None:
    blocks = actions.reshape(5, 5, actions.shape[-1])
    for index, values in enumerate(blocks):
        if np.max(np.abs(values - values[0])) <= 1e-8:
            continue
        variant = blocks.copy()
        variant[index] = np.roll(values, 1, axis=0)
        output = variant.reshape(actions.shape)
        if not np.array_equal(output, actions):
            return output
    return None


def artificial_candidates(
    expert: np.ndarray, seed: int
) -> tuple[list[str], np.ndarray]:
    rows = [("expert_suffix", expert)]
    rows.append(("reverse", expert[::-1].copy()))
    ordered = non_identity_order(expert)
    if ordered is not None:
        rows.append(("order_permutation", ordered))
    rows.append(
        (
            "amplitude_sign_reflection",
            expert * np.asarray([1, -1, 1, -1, 1], dtype=np.float32),
        )
    )
    rng = np.random.default_rng(seed)
    for index in range(8):
        rows.append(
            (
                f"random_{index}",
                rng.uniform(-1.0, 1.0, size=expert.shape).astype(np.float32),
            )
        )
    sigmas = (0.01, 0.02, 0.05, 0.1)
    for index in range(8):
        sigma = sigmas[index % len(sigmas)]
        rows.append(
            (
                f"expert_neighborhood_{index}",
                np.clip(
                    expert
                    + rng.normal(0.0, sigma, size=expert.shape).astype(
                        np.float32
                    ),
                    -1.0,
                    1.0,
                ),
            )
        )
    return [name for name, _ in rows], np.stack([value for _, value in rows])


def score_candidates(
    model,
    current_image: np.ndarray,
    goal_image: np.ndarray,
    normalized_actions: np.ndarray,
    transform,
    device,
    batch_size: int = 16,
) -> np.ndarray:
    current = transform_pixels(
        current_image, transform, torch.bfloat16
    )[None, None, None].to(device)
    goal = transform_pixels(goal_image, transform, torch.bfloat16)[
        None, None, None
    ].to(device)
    actions = torch.as_tensor(
        normalized_actions[None], dtype=torch.bfloat16, device=device
    )
    outputs = []
    with torch.inference_mode():
        for start in range(0, actions.size(1), batch_size):
            end = min(start + batch_size, actions.size(1))
            count = end - start
            info = {
                "pixels": current.expand(1, count, 1, 3, 224, 224),
                "goal": goal.expand(1, count, 1, 3, 224, 224),
                "action": torch.zeros(
                    (1, count, 1, 25),
                    dtype=torch.bfloat16,
                    device=device,
                ),
            }
            cost = model.lewm.get_cost(info, actions[:, start:end])
            outputs.append(cost.float().cpu())
    return torch.cat(outputs, dim=1).numpy()[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=("development", "confirmation"), required=True
    )
    parser.add_argument("--parent-manifest", default=None)
    args = parser.parse_args()
    parent_manifest_path = (
        Path(args.parent_manifest)
        if args.parent_manifest
        else RUN_ROOT / "parents_v2/parent_manifest_v2.json"
    )
    parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    parents = [
        row
        for row in parent_manifest["parents"]
        if row["split"] == args.split
    ]
    if not parents:
        raise RuntimeError(f"No parents for split {args.split}")
    direct_rows = [
        json.loads(line)
        for line in (RUN_ROOT / "direct_bank_v2/episodes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    direct_map = {
        (row["task_id"], row["episode_id"]): row for row in direct_rows
    }
    output_root = ensure_dir(
        RUN_ROOT / f"candidate_pools_v1/{args.split}"
    )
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
    env = None
    records = []
    try:
        for parent in parents:
            parent_key = parent["parent_key"]
            output_path = output_root / f"{parent_key}.npz"
            metadata_path = output_root / f"{parent_key}.json"
            if output_path.exists() and metadata_path.exists():
                records.append(json.loads(metadata_path.read_text(encoding="utf-8")))
                continue
            env = make_env()
            direct = direct_map[(parent["task_id"], parent["episode_id"])]
            seed = int(parent["reset_seed"])
            env.action_space.seed(seed)
            observation, info = env.reset(
                seed=seed,
                options={
                    "task_id": int(parent["task_id"]),
                    "render_goal": False,
                },
            )
            actions = np.asarray(direct["actions"], dtype=np.float32)
            prefix_length = int(parent["prefix_length"])
            env.unwrapped._terminate_at_goal = False
            for action in actions[:prefix_length]:
                observation, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    raise AssertionError(
                        f"Prefix terminated for {parent_key}"
                    )
            env.unwrapped._terminate_at_goal = True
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
            with np.load(
                Path(parent["parent_directory"]) / "states_v1.npz"
            ) as parent_state:
                prefix_errors = [
                    float(
                        np.max(
                            np.abs(
                                np.asarray(info["qpos"])
                                - np.asarray(parent_state["prefix_qpos"])
                            )
                        )
                    ),
                    float(
                        np.max(
                            np.abs(
                                np.asarray(info["qvel"])
                                - np.asarray(parent_state["prefix_qvel"])
                            )
                        )
                    ),
                    float(
                        np.max(
                            np.abs(
                                np.asarray(env.unwrapped._data.mocap_pos)
                                - np.asarray(parent_state["prefix_target"])
                            )
                        )
                    ),
                ]
            if max(prefix_errors) > 1e-6:
                raise AssertionError(
                    f"Prefix state mismatch for {parent_key}: {prefix_errors}"
                )
            current_t = transform_pixels(
                prefix_image, transform, torch.bfloat16
            )[None, None].to(device)
            goal_t = transform_pixels(
                goal_image, transform, torch.bfloat16
            )[None, None].to(device)
            solver = RecordingGaussianCEM(
                model,
                candidates=300,
                rounds=30,
                elites=30,
                seed=seed + 25_250,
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
            natural_clip_fraction = float(
                np.mean(np.abs(natural_physical) > 1.0)
            )
            natural_physical = np.clip(
                natural_physical, -1.0, 1.0
            ).astype(np.float32)
            natural_costs_solver = (
                solver.recorded_costs[0].numpy().astype(np.float64)
            )
            natural_executed_normalized = (
                (natural_physical - scaler.mean) / scaler.std
            ).astype(np.float32).reshape(300, 5, 25)
            natural_costs_executed = score_candidates(
                model,
                prefix_image,
                goal_image,
                natural_executed_normalized,
                transform,
                device,
            )
            expert = actions[
                int(parent["recorded_first_success_step"]) - 25 :
                int(parent["recorded_first_success_step"])
            ]
            artificial_names, artificial_physical = artificial_candidates(
                expert, seed + 26_260
            )
            artificial_normalized = (
                (artificial_physical - scaler.mean) / scaler.std
            ).astype(np.float32).reshape(
                len(artificial_physical), 5, 25
            )
            artificial_costs = score_candidates(
                model,
                prefix_image,
                goal_image,
                artificial_normalized,
                transform,
                device,
            )
            all_actions = np.concatenate(
                [natural_physical, artificial_physical], axis=0
            ).astype(np.float32)
            all_costs = np.concatenate(
                [natural_costs_executed, artificial_costs], axis=0
            ).astype(np.float64)
            source = np.asarray(
                ["natural_cem_final_round"] * 300 + artificial_names,
                dtype=object,
            )
            with guarded_write(output_path).open("wb") as handle:
                np.savez_compressed(
                    handle,
                    actions=all_actions,
                    predicted_cost=all_costs,
                    source=source,
                    natural_solver_cost=natural_costs_solver,
                    natural_clip_fraction=np.asarray(natural_clip_fraction),
                    expert=expert.astype(np.float32),
                )
            metadata = {
                "parent_key": parent_key,
                "task_id": parent["task_id"],
                "episode_id": parent["episode_id"],
                "split": args.split,
                "reset_seed": seed,
                "prefix_length": prefix_length,
                "pool_path": str(output_path),
                "pool_sha256": sha256(output_path),
                "current_pixels": str(
                    Path(parent["parent_directory"]) / "prefix.png"
                ),
                "goal_pixels": str(
                    Path(parent["parent_directory"]) / "goal.png"
                ),
                "natural_candidates": 300,
                "artificial_candidates": len(artificial_names),
                "total_candidates": len(all_actions),
                "natural_clip_fraction": natural_clip_fraction,
                "model_checkpoint": str(LEWM_POLICY),
                "model_checkpoint_sha256": sha256(LEWM_POLICY),
            }
            write_json(metadata_path, metadata)
            records.append(metadata)
            print(
                json.dumps(
                    {
                        "parent": parent_key,
                        "candidates": len(all_actions),
                        "clip_fraction": natural_clip_fraction,
                    }
                ),
                flush=True,
            )
            env.close()
            env = None
    finally:
        if env is not None:
            env.close()
    summary = {
        "status": "completed",
        "split": args.split,
        "parents": len(records),
        "dynamic_candidates": sum(
            row["total_candidates"] for row in records
        ),
        "natural_candidates": sum(
            row["natural_candidates"] for row in records
        ),
        "artificial_candidates": sum(
            row["artificial_candidates"] for row in records
        ),
        "max_natural_clip_fraction": max(
            row["natural_clip_fraction"] for row in records
        ),
        "records": records,
    }
    write_json(output_root / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
