"""Generate 62 Native-i15 first-plan candidates for frozen confirmation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
import yaml
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2 as transforms

import stable_pretraining as spt
import stable_worldmodel as swm
from stable_worldmodel.policy import PlanConfig, WorldModelPolicy
from stable_worldmodel.solver import CEMSolver
from stable_worldmodel.solver.callbacks import Callback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    LEWM_ROOT,
    NATIVE_CHECKPOINT,
    NATIVE_POLICY,
    REPORT_ROOT,
    RUN_ROOT,
    ensure_dir,
    guard_read,
    guard_write,
    sha256,
    write_json_new,
)


class Recorder(Callback):
    def __init__(self, n_steps):
        super().__init__(reduction="none")
        self.n_steps = n_steps
        self.batches = []

    def reset(self):
        super().reset()
        self.batches = []

    def start_batch(self):
        super().start_batch()
        self.batches.append({"samples": [], "costs": [], "mean": None})

    def compute(self, **state):
        record = self.batches[-1]
        indices = torch.tensor([1, 2, 3, 4])
        record["samples"].append(
            state["candidates"][:, indices].detach().cpu()
        )
        record["costs"].append(state["costs"][:, indices].detach().cpu())
        if int(state["step"]) == self.n_steps - 1:
            record["mean"] = state["mean"].detach().cpu()
        return None

    @property
    def output_key(self):
        return "confirm_recorded_candidates"


class Solver(CEMSolver):
    def __init__(self, *args, n_steps, **kwargs):
        self.recorder = Recorder(n_steps)
        kwargs["callbacks"] = [self.recorder]
        super().__init__(*args, n_steps=n_steps, **kwargs)
        self.last_records = []

    def solve(self, info_dict, init_action=None):
        output = super().solve(info_dict, init_action)
        self.last_records = [
            {
                "samples": [value.clone() for value in row["samples"]],
                "costs": [value.clone() for value in row["costs"]],
                "mean": row["mean"].clone(),
            }
            for row in self.recorder.batches
        ]
        return output


class Policy(WorldModelPolicy):
    def get_action(self, info_dict, **kwargs):
        before = len(self.solver.last_records)
        action = super().get_action(info_dict, **kwargs)
        if len(self.solver.last_records) > before:
            self.captured = self.solver.last_records[-1:]
        return action


def load_model(device):
    config = json.loads(
        guard_read(NATIVE_CHECKPOINT / "config.json").read_text(encoding="utf-8")
    )
    model = hydra.utils.instantiate(config)
    model.load_state_dict(
        torch.load(
            guard_read(NATIVE_CHECKPOINT / "weights.pt"),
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


def scaler_from_config(config):
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(config["mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(config["scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_**2
    scaler.n_features_in_ = len(scaler.mean_)
    scaler.n_samples_seen_ = 1
    return scaler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner-seed", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    output = RUN_ROOT / "shared/confirm_candidates" / args.run_id
    ensure_dir(output)
    if any(output.iterdir()):
        raise FileExistsError(output)
    manifest = json.loads(
        guard_read(REPORT_ROOT / "confirm_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    scenes = manifest["scenes"]
    policy_config = yaml.safe_load(
        guard_read(NATIVE_POLICY).read_text(encoding="utf-8")
    )
    planner = policy_config["planner"]
    cem = planner["cem"]
    device = torch.device("cuda")
    model = load_model(device)
    scaler = scaler_from_config(policy_config["action_scaler"])
    solver = Solver(
        model=model,
        batch_size=int(cem["batch_size"]),
        num_samples=int(cem["num_samples"]),
        var_scale=float(cem["var_scale"]),
        n_steps=int(cem["n_steps"]),
        topk=int(cem["topk"]),
        device=str(device),
        seed=args.planner_seed,
    )
    policy = Policy(
        solver=solver,
        config=PlanConfig(
            horizon=int(planner["horizon"]),
            receding_horizon=int(planner["receding_horizon"]),
            action_block=int(planner["action_block"]),
            warm_start=bool(planner["warm_start"]),
        ),
        process={"action": scaler},
        transform={"pixels": image_transform(), "goal": image_transform()},
    )
    world = swm.World(
        "swm/PushT-v1",
        num_envs=len(scenes),
        image_shape=(224, 224),
        max_episode_steps=50,
    )
    world.set_policy(policy)
    world.reset(
        seed=[int(scene["seed"]) for scene in scenes],
        options=[
            {
                "state": np.asarray(scene["initial_state"], dtype=np.float64),
                "goal_state": np.asarray(scene["goal_state"], dtype=np.float64),
            }
            for scene in scenes
        ],
    )
    policy.get_action(world.infos)
    records = solver.last_records
    zero = scaler.transform(np.zeros((1, 2), dtype=np.float64))[0]
    zero = np.tile(zero, (5, 5, 1)).reshape(5, 10)
    candidates = []
    costs = []
    for record in records:
        samples = torch.stack(record["samples"], dim=0)[:, 0]
        sample_costs = torch.stack(record["costs"], dim=0)[:, 0]
        candidates.append(
            np.concatenate(
                [
                    record["mean"][0].numpy()[None],
                    zero[None].astype(np.float32),
                    samples.reshape(-1, 5, 10).numpy(),
                ],
                axis=0,
            )
        )
        costs.append(
            np.concatenate(
                [
                    np.asarray([np.nan, np.nan], dtype=np.float32),
                    sample_costs.reshape(-1).numpy(),
                ]
            )
        )
    candidates = np.stack(candidates)
    costs = np.stack(costs)
    if candidates.shape != (len(scenes), 62, 5, 10):
        raise AssertionError(candidates.shape)
    np.savez_compressed(
        guard_write(output / "candidates.npz"),
        candidates=candidates,
        costs=costs,
        scene_index=np.arange(len(scenes), dtype=np.int64),
    )
    write_json_new(
        output / "manifest.json",
        {
            "classification": "FROZEN_CONFIRM_FIRST_PLAN_CANDIDATES",
            "planner_seed": args.planner_seed,
            "scene_count": len(scenes),
            "candidate_count": 62,
            "native_checkpoint_sha256": sha256(
                NATIVE_CHECKPOINT / "weights.pt"
            ),
            "protocol_sha256": sha256(REPORT_ROOT / "protocol.yaml"),
            "candidate_sha256": sha256(output / "candidates.npz"),
        },
    )
    world.close()
    print(json.dumps({"run_id": args.run_id, "scenes": len(scenes)}))


if __name__ == "__main__":
    main()
