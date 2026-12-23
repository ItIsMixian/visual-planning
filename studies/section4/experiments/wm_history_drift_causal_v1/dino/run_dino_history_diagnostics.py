"""DINO-WM native-patch causal localization on frozen fixed candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

THIS = Path(__file__).resolve()
EXPERIMENT_ROOT = THIS.parents[1]
sys.path.insert(0, str(EXPERIMENT_ROOT))
sys.path.insert(0, str(THIS.parent))

from common import (
    H300,
    H300_CANDIDATES,
    H300_EVAL,
    REPORT_ROOT,
    RUN_ROOT,
    ensure_dir,
    guard_read,
    guard_write,
    sha256,
    write_json_new,
)
from dino_adapter import (
    CHECKPOINT_SHA,
    combine_tokens,
    dino_actions,
    encode_observations,
    latent_mse,
    load_dino,
    prepare_goal,
    prepare_initial,
    rank_metrics,
    roll_from_prefix,
    score_latents,
)
from shared.physical_cache import load_physical_cache


RESET_POINTS = (1, 2, 3, 4)
SLOTS = (2, 3, 4)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
STRUCTURE_SEEDS = (0, 1, 2, 3, 4)


def geometry(goal, finals):
    goal = np.asarray(goal, dtype=np.float64)
    finals = np.asarray(finals, dtype=np.float64)
    position = np.linalg.norm(finals[:, :4] - goal[None, :4], axis=1)
    delta = finals[:, 4] - goal[4]
    angle = np.abs(np.mod(delta + np.pi, 2 * np.pi) - np.pi)
    margin = np.maximum(position / 20.0, angle / (np.pi / 9.0))
    return position, angle, margin


def replay_contacts(raw_env, scene, physical):
    """Replay each frozen action sequence in DINO-WM's native PushT env."""
    env = raw_env.unwrapped
    env.update_env({"shape": "T"})
    seed = int(scene.get("seed", scene["start_step"]))
    initial_state = np.asarray(scene["initial_state"], dtype=np.float64)
    contacts = np.zeros((len(physical), 25), dtype=np.int32)
    final = np.zeros((len(physical), 7), dtype=np.float64)
    for candidate in range(len(physical)):
        env.seed(seed)
        env.reset_to_state = initial_state
        env.reset()
        for step in range(25):
            _, _, _, info = env.step(
                np.asarray(physical[candidate, step], dtype=np.float64)
            )
            contacts[candidate, step] = int(info["n_contacts"])
            final[candidate] = np.asarray(info["state"], dtype=np.float64)
    blocks = contacts.reshape(len(physical), 5, 5).sum(axis=2)
    first = np.full(len(physical), -1, dtype=np.int32)
    release = np.full(len(physical), -1, dtype=np.int32)
    recontact = np.full(len(physical), -1, dtype=np.int32)
    for candidate in range(len(physical)):
        hit = np.flatnonzero(contacts[candidate] > 0)
        if len(hit):
            first[candidate] = int(hit[0] + 1)
            after = np.flatnonzero(
                (contacts[candidate, hit[0] + 1 :] == 0)
            )
            if len(after):
                release[candidate] = int(
                    hit[0] + after[0] + 2
                )
                base = release[candidate]
                again = np.flatnonzero(contacts[candidate, base:] > 0)
                if len(again):
                    recontact[candidate] = int(base + again[0] + 1)
    return contacts, blocks, first, release, recontact, final


def encode_cached_history(dino, physics):
    """Encode the exact shared replay frames, not a DINO-local re-render."""
    frames = np.asarray(physics["macro_frames"], dtype=np.uint8)
    states = np.asarray(physics["macro_states"], dtype=np.float64)
    proprio = np.concatenate(
        [states[..., :2], states[..., 5:7]], axis=-1
    ).astype(np.float32)
    visual_t = []
    proprio_t = []
    for timestep in range(6):
        encoded = encode_observations(
            dino,
            frames[:, timestep, None],
            proprio[:, timestep, None],
        )
        visual_t.append(encoded["visual"])
        proprio_t.append(encoded["proprio"])
    return {
        "visual": torch.stack(visual_t, dim=1),
        "proprio": torch.stack(proprio_t, dim=1),
    }


def encode_cached_goal(dino, physics, scene):
    frame = np.asarray(physics["goal_frame"], dtype=np.uint8)[None, None]
    goal_state = np.asarray(scene["goal_state"], dtype=np.float64)
    proprio = np.concatenate(
        [goal_state[None, :2], goal_state[None, 5:7]], axis=-1
    )[None].astype(np.float32)
    return encode_observations(dino, frame, proprio)


def encode_macro_states(dino, seed, macro_states):
    count = macro_states.shape[0]
    visual_t = []
    proprio_t = []
    initial_obs = None
    for timestep in range(6):
        if timestep == 0:
            initial_obs, _ = prepare_initial(
                dino["raw_env"], seed, macro_states[0, 0]
            )
            visual = np.repeat(initial_obs["visual"], count, axis=0)
            proprio = np.repeat(initial_obs["proprio"], count, axis=0)
        else:
            visual_rows = []
            proprio_rows = []
            for state in macro_states[:, timestep]:
                obs, actual = prepare_initial(
                    dino["raw_env"], seed, state
                )
                if np.max(np.abs(actual - state)) > 1e-4:
                    raise AssertionError("DINO state preparation mismatch")
                visual_rows.append(obs["visual"][0, 0])
                proprio_rows.append(obs["proprio"][0, 0])
            visual = np.stack(visual_rows)[:, None]
            proprio = np.stack(proprio_rows)[:, None]
        encoded = encode_observations(dino, visual, proprio)
        visual_t.append(encoded["visual"])
        proprio_t.append(encoded["proprio"])
    z_obs = {
        "visual": torch.stack(visual_t, dim=1),
        "proprio": torch.stack(proprio_t, dim=1),
    }
    return initial_obs, z_obs


def metrics_for_score(scores, success, margin):
    return rank_metrics(scores, success, margin)


def condition_row(condition, scores, success, margin, family):
    metrics = metrics_for_score(scores, success, margin)
    return {
        "condition": condition,
        "condition_family": family,
        **metrics,
    }


def make_rotations(dim, seed, slots, independent, device):
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    matrices = []
    for _ in range(slots if independent else 1):
        raw = torch.randn(
            dim, dim, generator=generator, device=device
        )
        matrix, _ = torch.linalg.qr(raw)
        matrices.append(matrix)
    return matrices


def state_mse(dino, predicted, observed):
    """MSE over the visual/proprio fields used by the native scorer.

    Action embeddings are token metadata for the next predictor call and are
    not part of endpoint ranking.  Including them in the error metric makes
    teacher-one-step and FREE differ even when their visual/proprio state is
    identical.
    """
    model = dino["model"]
    action_dim = int(model.action_dim)
    proprio_dim = int(model.proprio_dim)
    split = action_dim + proprio_dim
    p_visual = predicted[..., : -split]
    o_visual = observed[..., : -split]
    p_proprio = predicted[..., -split:-action_dim]
    o_proprio = observed[..., -split:-action_dim]
    return float(
        ((p_visual - o_visual) ** 2).mean().item()
        + ((p_proprio - o_proprio) ** 2).mean().item()
    )


def run_context(
    dino,
    context_index,
    scene,
    output_dir,
    physics_dir=None,
    profile="full",
):
    physics_dir = (
        physics_dir
        if physics_dir is not None
        else RUN_ROOT / "shared/development_physics_v1"
    )
    physics = load_physical_cache(
        guard_read(physics_dir / f"context_{context_index:03d}.npz")
    )
    scenario_id = scene.get("scenario_id") or scene.get("scene_id")
    if str(physics["scenario_id"][0]) != scenario_id:
        raise AssertionError("shared physical replay scenario mismatch")
    physical = np.asarray(
        physics["physical_actions"], dtype=np.float32
    ).reshape(62, 25, 2)
    normalized = torch.as_tensor(
        dino_actions(physical, dino["preprocessor"]),
        device=dino["device"],
    )
    final_states = np.asarray(physics["final_states"], dtype=np.float64)
    success = np.asarray(physics["endpoint_success"], dtype=bool)
    position, angle, margin = geometry(scene["goal_state"], final_states)

    contacts = np.asarray(physics["contacts"], dtype=np.int32)
    contact_blocks = np.asarray(physics["contact_blocks"], dtype=np.int32)
    first_contact = np.asarray(
        physics["first_contact_step"], dtype=np.int32
    )
    release = np.asarray(
        physics["contact_release_step"], dtype=np.int32
    )
    recontact = np.asarray(physics["recontact_step"], dtype=np.int32)
    replay_error = float(physics["replay_max_state_error"][0])
    macro_states = np.asarray(physics["macro_states"], dtype=np.float64)
    dino["raw_env"].update_env({"shape": "T"})
    seed = int(scene.get("seed", scene["start_step"]))
    _, true_obs = encode_macro_states(dino, seed, macro_states)
    true_z = combine_tokens(dino["model"], true_obs, normalized)
    goal_obs, goal_actual = prepare_goal(
        dino["raw_env"], seed, scene["goal_state"]
    )
    if np.max(
        np.abs(
            np.asarray(goal_actual)
            - np.asarray(scene["goal_state"], dtype=np.float64)
        )
    ) > 1e-4:
        raise AssertionError("DINO goal state mismatch")
    with torch.inference_mode():
        goal_z = dino["model"].encode_obs(
            {
                key: value.to(dino["device"])
                for key, value in dino["preprocessor"].transform_obs(
                    goal_obs
                ).items()
            }
        )
        # FREE and SHAM share one implementation path so a score difference
        # cannot be attributed to tensor re-initialization bookkeeping.
        free_z = roll_from_prefix(
            dino["model"], true_z[:, :1], normalized, 0
        )

    one_step = []
    for timestep in range(1, 6):
        start = max(0, timestep - 3)
        with torch.inference_mode():
            predicted = dino["model"].predict(
                true_z[:, start:timestep]
            )[:, -1]
        one_step.append(predicted)
    one_step = torch.stack(one_step, dim=1)

    conditions = {}

    def add(name, z_or_scores, family):
        if isinstance(z_or_scores, torch.Tensor):
            with torch.inference_mode():
                scores = (
                    score_latents(dino["model"], z_or_scores, goal_z)
                    .detach()
                    .cpu()
                    .numpy()
                )
        else:
            scores = np.asarray(z_or_scores)
        conditions[name] = {
            "scores": scores,
            "metrics": condition_row(name, scores, success, margin, family),
        }

    add("TRUE", true_z, "endpoint")
    add("FREE", free_z, "free")
    add("ONE_STEP", one_step, "teacher")
    reset_points = RESET_POINTS if profile == "full" else (4,)
    for k in reset_points:
        reset = roll_from_prefix(
            dino["model"], true_z[:, : k + 1], normalized, k
        )
        sham = roll_from_prefix(
            dino["model"], free_z[:, : k + 1], normalized, k
        )
        add(f"RESET_{k}", reset, "reset")
        add(f"SHAM_{k}", sham, "sham")

    intervention_steps = (2, 3, 4) if profile == "full" else (4,)
    for intervention_step in intervention_steps:
        history_slots = tuple(
            range(intervention_step - 2, intervention_step + 1)
        )
        for mask in range(8):
            prefix = free_z[:, : intervention_step + 1].clone()
            selected = []
            for bit, slot in enumerate(history_slots):
                if mask & (1 << bit):
                    prefix[:, slot] = true_z[:, slot]
                    selected.append(slot)
            result = roll_from_prefix(
                dino["model"],
                prefix,
                normalized,
                intervention_step,
            )
            suffix = (
                "".join(str(value) for value in selected)
                if selected
                else "NONE"
            )
            add(
                f"SLOT_t{intervention_step}_{suffix}",
                result,
                f"slot_t{intervention_step}",
            )

    for alpha in ALPHAS:
        prefix = free_z[:, :5].clone()
        for slot in SLOTS:
            prefix[:, slot] = (
                true_z[:, slot]
                + float(alpha) * (free_z[:, slot] - true_z[:, slot])
            )
        result = roll_from_prefix(
            dino["model"], prefix, normalized, 4
        )
        add(f"ALPHA_{alpha:.2f}", result, "dose")

    error = free_z[:, 2:5] - true_z[:, 2:5]
    dim = error.shape[-1]
    structure_seeds = STRUCTURE_SEEDS if profile == "full" else ()
    for seed_value in structure_seeds:
        # One common feature transform preserves cross-slot Gram structure.
        common_q = make_rotations(
            dim, 9000 + seed_value, 3, False, dino["device"]
        )[0]
        common_error = torch.einsum("btpd,de->btpe", error, common_q)
        common_prefix = free_z[:, :5].clone()
        common_prefix[:, 2:5] = true_z[:, 2:5] + common_error
        common_result = roll_from_prefix(
            dino["model"], common_prefix, normalized, 4
        )
        add(f"STRUCT_COMMON_{seed_value}", common_result, "structure")

        # Independent slot transforms preserve slot norms but destroy the
        # original cross-slot Gram relation.
        independent_q = make_rotations(
            dim, 10000 + seed_value, 3, True, dino["device"]
        )
        independent_error = torch.stack(
            [
                torch.einsum("bpd,de->bpe", error[:, index], matrix)
                for index, matrix in enumerate(independent_q)
            ],
            dim=1,
        )
        independent_prefix = free_z[:, :5].clone()
        independent_prefix[:, 2:5] = (
            true_z[:, 2:5] + independent_error
        )
        independent_result = roll_from_prefix(
            dino["model"], independent_prefix, normalized, 4
        )
        add(
            f"STRUCT_INDEPENDENT_{seed_value}",
            independent_result,
            "structure",
        )

    free_np = free_z.detach().cpu().numpy()
    true_np = true_z.detach().cpu().numpy()
    one_np = one_step.detach().cpu().numpy()
    score_npz = {}
    condition_rows = []
    for name, payload in conditions.items():
        score_npz[name] = payload["scores"]
        row = {
            "context_index": context_index,
            "scene_id": scenario_id,
            "original_demo_id": int(scene["original_demo_id"]),
            "physical_replay_max_state_error": replay_error,
            "sham_free_max_score_difference": (
                float(
                    np.max(
                        np.abs(
                            conditions["SHAM_4"]["scores"]
                            - conditions["FREE"]["scores"]
                        )
                    )
                )
                if "SHAM_4" in conditions
                else np.nan
            ),
            **payload["metrics"],
        }
        condition_rows.append(row)

    time_rows = []
    for timestep in range(1, 6):
        for candidate in range(62):
            time_rows.append(
                {
                    "context_index": context_index,
                    "scene_id": scenario_id,
                    "original_demo_id": int(scene["original_demo_id"]),
                    "candidate_index": candidate,
                    "model_step": timestep,
                    "free_mse": state_mse(
                        dino,
                        free_z[candidate, timestep],
                        true_z[candidate, timestep],
                    ),
                    "teacher_one_step_mse": state_mse(
                        dino,
                        one_step[candidate, timestep - 1],
                        true_z[candidate, timestep],
                    ),
                    "first_contact_step": int(first_contact[candidate]),
                    "contact_release_step": int(release[candidate]),
                    "recontact_step": int(recontact[candidate]),
                    "contact_in_blocks": int(
                        contact_blocks[candidate, :timestep].sum()
                    ),
                    "endpoint_success": int(success[candidate]),
                    "margin": float(margin[candidate]),
                }
            )

    np.savez_compressed(
        guard_write(output_dir / f"context_{context_index:03d}_scores.npz"),
        success=success,
        margin=margin,
        first_contact_step=first_contact,
        contact_blocks=contact_blocks,
        **{f"score_{key}": value for key, value in score_npz.items()},
    )
    pd.DataFrame(time_rows).to_csv(
        guard_write(output_dir / f"context_{context_index:03d}_time.csv"),
        index=False,
    )
    pd.DataFrame(condition_rows).to_csv(
        guard_write(
            output_dir / f"context_{context_index:03d}_conditions.csv"
        ),
        index=False,
    )
    shams = conditions.get("SHAM_4", {}).get("scores")
    free_scores = conditions["FREE"]["scores"]
    sham_identity = (
        float(np.max(np.abs(shams - free_scores)))
        if shams is not None
        else None
    )
    return {
        "context_index": context_index,
        "candidates": 62,
        "coverage": int(success.any()),
        "FREE": conditions["FREE"]["metrics"],
        "TRUE": conditions["TRUE"]["metrics"],
        "ONE_STEP": conditions["ONE_STEP"]["metrics"],
        "RESET_4": conditions["RESET_4"]["metrics"],
        "SHAM_4": conditions["SHAM_4"]["metrics"],
        "sham_free_max_score_difference": sham_identity,
        "physical_replay_max_state_error": replay_error,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="dev_v1")
    parser.add_argument(
        "--cohort",
        choices=("development", "confirmation"),
        default="development",
    )
    parser.add_argument("--planner-seed", type=int, default=42)
    parser.add_argument("--physics-run-id", default="confirm_physics_v3")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    run_dir = RUN_ROOT / "agent_c" / args.run_id
    if args.cohort == "confirmation":
        run_dir = run_dir / f"seed{args.planner_seed}"
    ensure_dir(run_dir)
    if any(run_dir.iterdir()) and not (run_dir / "contexts").exists():
        raise FileExistsError(run_dir)
    output_dir = ensure_dir(run_dir / "contexts")
    if args.cohort == "development":
        manifest = json.loads(
            guard_read(
                REPORT_ROOT / "development_manifest.json"
            ).read_text(encoding="utf-8")
        )
        indices = list(manifest["context_indices"])
        scenarios = json.loads(
            guard_read(H300).read_text(encoding="utf-8")
        )["scenarios"]
        physics_dir = RUN_ROOT / "shared/development_physics_v1"
    else:
        manifest = json.loads(
            guard_read(
                REPORT_ROOT / "confirm_manifest.json"
            ).read_text(encoding="utf-8")
        )
        scenarios = manifest["scenes"]
        indices = list(range(len(scenarios)))
        physics_dir = (
            RUN_ROOT
            / "shared"
            / args.physics_run_id
            / f"seed{args.planner_seed}"
        )
    end = len(indices) if args.end is None else args.end
    selected = indices[args.start:end]
    dino = load_dino()
    started = time.perf_counter()
    summaries = []
    for context_index in selected:
        row_path = output_dir / f"context_{context_index:03d}_conditions.csv"
        if row_path.exists():
            print(
                json.dumps(
                    {
                        "context_index": context_index,
                        "status": "already_complete",
                    }
                ),
                flush=True,
            )
            continue
        summary = run_context(
            dino,
            context_index,
            scenarios[context_index],
            output_dir,
            physics_dir,
            profile=(
                "full"
                if args.cohort == "development"
                else "confirm_core"
            ),
        )
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    dino["raw_env"].close()
    complete = sorted(output_dir.glob("context_*_conditions.csv"))
    if len(complete) != len(indices):
        status_path = run_dir / "partial_status.json"
        if not status_path.exists():
            write_json_new(
                status_path,
                {
                    "requested_start": args.start,
                    "requested_end": end,
                    "complete_contexts": len(complete),
                    "total_contexts": len(indices),
                    "cohort": args.cohort,
                    "planner_seed": args.planner_seed,
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
        return 0
    time_frames = [
        pd.read_csv(path)
        for path in sorted(output_dir.glob("context_*_time.csv"))
    ]
    condition_frames = [
        pd.read_csv(path)
        for path in sorted(output_dir.glob("context_*_conditions.csv"))
    ]
    time_frame = pd.concat(time_frames, ignore_index=True)
    condition_frame = pd.concat(condition_frames, ignore_index=True)
    time_frame.to_csv(
        guard_write(run_dir / "time_resolved_errors.csv"),
        index=False,
    )
    condition_frame.to_csv(
        guard_write(run_dir / "historical_interventions.csv"),
        index=False,
    )
    summary = {
        "classification": "DINO_NATIVE_PATCH_HISTORY_DIAGNOSTIC",
        "cohort": args.cohort,
        "planner_seed": args.planner_seed,
        "checkpoint_sha256": CHECKPOINT_SHA,
        "manifest_sha256": sha256(
            REPORT_ROOT
            / (
                "development_manifest.json"
                if args.cohort == "development"
                else "confirm_manifest.json"
            )
        ),
        "contexts": len(indices),
        "candidate_count": 62,
        "history_length": int(dino["model"].num_hist),
        "model_steps": 5,
        "environment_pairs_per_value": 5,
        "elapsed_seconds": time.perf_counter() - started,
        "conditions": sorted(condition_frame.condition.unique()),
        "physical_replay_max_error": float(
            condition_frame.get(
                "physical_replay_max_state_error",
                pd.Series([np.nan]),
            ).iloc[0]
        )
        if "physical_replay_max_state_error" in condition_frame
        else None,
    }
    write_json_new(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
