"""Small DINO-WM adapter for native patch-history interventions."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

from common import DINO_CHECKPOINT, DINO_ROOT


VENDOR = DINO_ROOT / "vendor/dino_wm"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

CHECKPOINT_SHA = (
    "e909f0cec958fc0b49a79f2e85730ae6b5f83dee61a224705f91883eb3bb74c5"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dino():
    os.environ["DATASET_DIR"] = str(DINO_ROOT / "datasets")
    os.environ["TORCH_HOME"] = str(DINO_ROOT / "cache/torch")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import gym
    import hydra
    import env  # noqa: F401
    from datasets.pusht_dset import PushTDataset
    from omegaconf import OmegaConf
    from plan import load_model
    from preprocessor import Preprocessor

    if file_sha256(DINO_CHECKPOINT) != CHECKPOINT_SHA:
        raise RuntimeError("DINO checkpoint hash mismatch")
    model_dir = DINO_ROOT / "checkpoints/outputs/pusht"
    config = OmegaConf.load(model_dir / "hydra.yaml")
    transform = hydra.utils.call(
        OmegaConf.to_container(config.env.dataset.transform, resolve=True),
        img_size=config.img_size,
    )
    dataset = PushTDataset(
        transform=transform,
        data_path=str(DINO_ROOT / "datasets/pusht_noise/val"),
        normalize_action=True,
        with_velocity=True,
    )
    preprocessor = Preprocessor(
        action_mean=dataset.action_mean,
        action_std=dataset.action_std,
        state_mean=dataset.state_mean,
        state_std=dataset.state_std,
        proprio_mean=dataset.proprio_mean,
        proprio_std=dataset.proprio_std,
        transform=dataset.transform,
    )
    device = torch.device("cuda")
    model = load_model(
        DINO_CHECKPOINT,
        config,
        config.num_action_repeat,
        device=device,
    )
    # VisualWorldModel.eval() follows the older torch convention and does
    # not return self, so it must not be chained on construction.
    model.eval()
    plan_config = OmegaConf.load(VENDOR / "conf/plan_pusht.yaml")
    objective = hydra.utils.call(
        OmegaConf.to_container(plan_config.objective, resolve=True)
    )
    env = gym.make("pusht")
    env.update_env({"shape": "T"})
    return {
        "gym": gym,
        "model": model,
        "preprocessor": preprocessor,
        "objective": objective,
        "raw_env": env,
        "device": device,
        "config": config,
    }


def prepare_observation(raw_env, seed: int, state):
    state = np.asarray(state, dtype=np.float64)
    env = raw_env.unwrapped
    env.seed(int(seed))
    env.reset_to_state = state
    raw_env.reset()
    env.agent.velocity = tuple(float(value) for value in state[5:7])
    env.agent.position = tuple(float(value) for value in state[:2])
    env.block.angle = float(state[4])
    env.block.position = tuple(float(value) for value in state[2:4])
    env.space.reindex_shapes_for_body(env.agent)
    env.space.reindex_shapes_for_body(env.block)
    actual_state = np.asarray(env._get_obs(), dtype=np.float64)
    visual = np.asarray(env._render_frame("rgb_array"), dtype=np.uint8)
    proprio = actual_state[:2]
    if len(actual_state) == 7:
        proprio = np.concatenate((proprio, actual_state[5:]))
    obs = {
        "visual": visual[None, None],
        "proprio": np.asarray(proprio, dtype=np.float32)[None, None],
    }
    return obs, actual_state


def prepare_initial(raw_env, seed: int, state):
    return prepare_observation(raw_env, seed, state)


def prepare_goal(raw_env, seed: int, state):
    return prepare_observation(raw_env, seed, state)


def dino_actions(physical_actions, preprocessor):
    physical = np.asarray(physical_actions, dtype=np.float32)
    tensor = torch.as_tensor(physical.reshape(len(physical), 5, 5, 2))
    return preprocessor.normalize_actions(tensor).reshape(
        len(physical), 5, 10
    )


def transform_obs(dino, obs):
    return {
        key: value.to(dino["device"])
        for key, value in dino["preprocessor"].transform_obs(obs).items()
    }


def encode_observations(dino, visual, proprio, batch=128):
    outputs = []
    for start in range(0, len(visual), batch):
        obs = {
            "visual": np.asarray(visual[start : start + batch]),
            "proprio": np.asarray(proprio[start : start + batch]),
        }
        with torch.inference_mode():
            outputs.append(dino["model"].encode_obs(transform_obs(dino, obs)))
    return {
        key: torch.cat([value[key][:, 0] for value in outputs], dim=0)
        for key in outputs[0]
    }


def combine_tokens(model, z_obs, actions):
    timesteps = z_obs["visual"].shape[1]
    if actions.shape[1] < timesteps:
        actions = torch.cat(
            [
                actions,
                torch.zeros(
                    actions.shape[0],
                    timesteps - actions.shape[1],
                    actions.shape[2],
                    dtype=actions.dtype,
                    device=actions.device,
                ),
            ],
            dim=1,
        )
    actions = actions[:, :timesteps]
    visual = z_obs["visual"]
    proprio = z_obs["proprio"].unsqueeze(2).expand(
        -1, -1, visual.shape[2], -1
    )
    action = model.action_encoder(actions).unsqueeze(2).expand(
        -1, -1, visual.shape[2], -1
    )
    return torch.cat([visual, proprio, action], dim=3)


def roll_from_prefix(model, prefix, actions, start):
    z = prefix.clone()
    z = model.replace_actions_from_z(z, actions[:, : start + 1])
    for timestep in range(start, actions.shape[1]):
        with torch.inference_mode():
            predicted = model.predict(z[:, -model.num_hist :])
        new = predicted[:, -1:].clone()
        next_index = timestep + 1
        if next_index < actions.shape[1]:
            next_action = actions[:, next_index : next_index + 1]
        else:
            next_action = torch.zeros_like(actions[:, :1])
        new = model.replace_actions_from_z(
            new, next_action
        )
        z = torch.cat([z, new], dim=1)
    return z


def score_latents(model, z, goal):
    z_obs, _ = model.separate_emb(z)
    visual = (z_obs["visual"][:, -1] - goal["visual"][:, -1]) ** 2
    proprio = (z_obs["proprio"][:, -1] - goal["proprio"][:, -1]) ** 2
    return visual.flatten(1).mean(1) + proprio.mean(1)


def rank_metrics(scores, success, margin):
    scores = np.asarray(scores, dtype=np.float64)
    success = np.asarray(success, dtype=bool)
    margin = np.asarray(margin, dtype=np.float64)
    order = np.argsort(scores, kind="stable")
    selected = int(order[0])
    viable = np.flatnonzero(success)
    if len(viable):
        best_success = int(viable[np.argmin(scores[viable])])
        best_rank = 1 + int(np.sum(scores < scores[best_success]))
    else:
        best_success = -1
        best_rank = None
    pair_gap = (
        float(scores[selected] - scores[best_success])
        if len(viable)
        else None
    )
    return {
        "selected_index": selected,
        "selected_success": int(success[selected]),
        "successful_candidates": int(success.sum()),
        "best_success_index": best_success,
        "best_success_rank": best_rank,
        "selected_margin": float(margin[selected]),
        "best_margin": float(margin.min()),
        "margin_regret": float(margin[selected] - margin.min()),
        "selected_minus_best_success_score": pair_gap,
    }


def latent_mse(pred, true):
    return ((pred - true) ** 2).float().mean().item()


