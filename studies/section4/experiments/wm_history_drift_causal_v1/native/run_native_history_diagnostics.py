"""Native LeWM predictive-history causal localization on fixed candidates."""

from __future__ import annotations

import argparse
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

from common import (  # noqa: E402
    H300,
    REPORT_ROOT,
    RUN_ROOT,
    ensure_dir,
    guard_read,
    guard_write,
    sha256,
    write_json_new,
)
from native_model import (  # noqa: E402
    CHECKPOINT,
    image_transform,
    load_model,
    process_frames,
    rank_metrics,
)
from shared.physical_cache import load_physical_cache  # noqa: E402


RESET_POINTS = (1, 2, 3, 4)
SLOTS = (2, 3, 4)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
STRUCTURE_SEEDS = (0, 1, 2, 3, 4)


def encode_frames(model, pixels, image_tf, device, batch=128):
    outputs = []
    for start in range(0, len(pixels), batch):
        tensor = process_frames(
            pixels[start : start + batch], device, image_tf
        ).unsqueeze(1)
        with torch.inference_mode():
            outputs.append(
                model.encode({"pixels": tensor})["emb"][:, 0].detach().cpu()
            )
    return torch.cat(outputs, dim=0)


def rollout_to_terminal(
    model,
    prefix_emb,
    actions,
    history_size=3,
):
    """Roll a prefix to six states using LeWM's action-time convention.

    To predict state ``t``, LeWM consumes the embedding history and action
    ``t-1``.  A prefix of length ``L`` therefore uses actions ``L-1..4`` to
    reach states ``L..5``; the previous helper stopped too early at prefix
    length five.
    """
    emb = prefix_emb
    for target_state in range(prefix_emb.shape[1], 6):
        lo = max(0, target_state - history_size)
        history = min(history_size, emb.shape[1])
        with torch.inference_mode():
            predicted = model.predict(
                emb[:, -history:],
                model.action_encoder(actions[:, lo:target_state]),
            )[:, -1]
        emb = torch.cat([emb, predicted[:, None]], dim=1)
    return emb


def score_latents(latents, goal):
    return ((latents[:, -1] - goal[None]) ** 2).sum(dim=-1)


def geometry(goal, finals):
    goal = np.asarray(goal, dtype=np.float64)
    finals = np.asarray(finals, dtype=np.float64)
    position = np.linalg.norm(finals[:, :4] - goal[None, :4], axis=1)
    delta = finals[:, 4] - goal[4]
    angle = np.abs(np.mod(delta + np.pi, 2 * np.pi) - np.pi)
    margin = np.maximum(position / 20.0, angle / (np.pi / 9.0))
    return position, angle, margin


def orthogonal(dim, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    matrix, _ = torch.linalg.qr(
        torch.randn(dim, dim, generator=generator)
    )
    return matrix


def latent_mse(predicted, observed):
    return float(((predicted - observed) ** 2).float().mean().item())


def run_context(model, context_index, scene, physics_dir, output_dir, image_tf):
    physics = load_physical_cache(
        guard_read(physics_dir / f"context_{context_index:03d}.npz")
    )
    scenario_id = scene.get("scenario_id") or scene.get("scene_id")
    if str(physics["scenario_id"][0]) != scenario_id:
        raise AssertionError("shared physical replay scenario mismatch")
    actions = torch.as_tensor(
        np.asarray(physics["normalized_actions"], dtype=np.float32),
        device=model.device if hasattr(model, "device") else "cuda",
    )
    macro_frames = np.asarray(
        physics["macro_frames"]
        if "macro_frames" in physics
        else physics["frames"],
        dtype=np.uint8,
    )
    final_states = np.asarray(
        physics["final_states"]
        if "final_states" in physics
        else physics["step_states"][:, -1],
        dtype=np.float64,
    )
    success = np.asarray(physics["endpoint_success"], dtype=bool)
    device = actions.device
    true_z = torch.stack(
        [
            encode_frames(model, macro_frames[:, step], image_tf, device)
            for step in range(6)
        ],
        dim=1,
    ).to(device)
    goal_frame = np.asarray(physics["goal_frame"], dtype=np.uint8)
    goal_z = encode_frames(model, goal_frame[None], image_tf, device).to(device)[0]
    position, angle, margin = geometry(scene["goal_state"], final_states)

    free_z = rollout_to_terminal(model, true_z[:, :1], actions)
    teacher_next = []
    for target_state in range(1, 6):
        lo = max(0, target_state - 3)
        with torch.inference_mode():
            predicted = model.predict(
                true_z[:, lo:target_state],
                model.action_encoder(actions[:, lo:target_state]),
            )[:, -1]
        teacher_next.append(predicted)
    teacher_next = torch.stack(teacher_next, dim=1)
    # The final teacher-forced next-state prediction is the deployable endpoint
    # condition at model step 5. Earlier values are local one-step diagnostics.
    one_step = teacher_next

    conditions = {}

    def add(name, latents, family):
        scores = score_latents(latents, goal_z).detach().cpu().numpy()
        conditions[name] = {
            "scores": scores,
            "metrics": {
                "condition": name,
                "condition_family": family,
                **rank_metrics(scores, success, margin),
            },
        }

    add("TRUE", true_z, "endpoint")
    add("FREE", free_z, "free")
    add("ONE_STEP", teacher_next[:, -1:], "teacher")
    for reset_point in RESET_POINTS:
        reset = rollout_to_terminal(
            model, true_z[:, : reset_point + 1], actions
        )
        sham = rollout_to_terminal(
            model, free_z[:, : reset_point + 1], actions
        )
        add(f"RESET_{reset_point}", reset, "reset")
        add(f"SHAM_{reset_point}", sham, "sham")

    # Replace every subset of the three history slots at early, middle and
    # decision-time prefixes, then predict independently to the common end.
    for intervention_step in (2, 3, 4):
        slots = tuple(range(intervention_step - 2, intervention_step + 1))
        for mask in range(8):
            prefix = free_z[:, : intervention_step + 1].clone()
            selected = []
            for bit, slot in enumerate(slots):
                if mask & (1 << bit):
                    prefix[:, slot] = true_z[:, slot]
                    selected.append(slot)
            result = rollout_to_terminal(model, prefix, actions)
            suffix = (
                "".join(str(slot) for slot in selected)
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
        result = rollout_to_terminal(model, prefix, actions)
        add(f"ALPHA_{alpha:.2f}", result, "dose")

    error = free_z[:, 2:5] - true_z[:, 2:5]
    dim = error.shape[-1]
    for seed_value in STRUCTURE_SEEDS:
        common_q = orthogonal(dim, 9000 + seed_value).to(device)
        common_error = torch.einsum("btd,de->bte", error, common_q)
        common_prefix = free_z[:, :5].clone()
        common_prefix[:, 2:5] = true_z[:, 2:5] + common_error
        add(
            f"STRUCT_COMMON_{seed_value}",
            rollout_to_terminal(model, common_prefix, actions),
            "structure",
        )

        independent_errors = []
        for slot_index in range(3):
            matrix = orthogonal(dim, 10000 + 10 * seed_value + slot_index).to(device)
            independent_errors.append(
                torch.einsum("bd,de->be", error[:, slot_index], matrix)
            )
        independent_prefix = free_z[:, :5].clone()
        independent_prefix[:, 2:5] = (
            true_z[:, 2:5] + torch.stack(independent_errors, dim=1)
        )
        add(
            f"STRUCT_INDEPENDENT_{seed_value}",
            rollout_to_terminal(model, independent_prefix, actions),
            "structure",
        )

    score_npz = {name: payload["scores"] for name, payload in conditions.items()}
    base = {
        "context_index": context_index,
        "scene_id": scenario_id,
        "original_demo_id": int(scene["original_demo_id"]),
    }
    condition_rows = [
        {**base, **payload["metrics"]} for payload in conditions.values()
    ]
    contact_blocks = np.asarray(physics["contact_blocks"], dtype=np.int32)
    first_contact = np.asarray(physics["first_contact_step"], dtype=np.int32)
    release = np.asarray(physics["contact_release_step"], dtype=np.int32)
    recontact = np.asarray(physics["recontact_step"], dtype=np.int32)
    true_cpu = true_z.detach().cpu()
    free_cpu = free_z.detach().cpu()
    one_cpu = one_step.detach().cpu()
    time_rows = []
    for timestep in range(1, 6):
        for candidate in range(62):
            time_rows.append(
                {
                    **base,
                    "candidate_index": candidate,
                    "model_step": timestep,
                    "free_mse": latent_mse(
                        free_cpu[candidate, timestep],
                        true_cpu[candidate, timestep],
                    ),
                    "teacher_one_step_mse": latent_mse(
                        one_cpu[candidate, timestep - 1],
                        true_cpu[candidate, timestep],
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
        **{f"score_{name}": value for name, value in score_npz.items()},
    )
    pd.DataFrame(condition_rows).to_csv(
        guard_write(
            output_dir / f"context_{context_index:03d}_conditions.csv"
        ),
        index=False,
    )
    pd.DataFrame(time_rows).to_csv(
        guard_write(output_dir / f"context_{context_index:03d}_time.csv"),
        index=False,
    )
    return {
        "context_index": context_index,
        "coverage": int(success.any()),
        "sham_free_max_score_difference": float(
            np.max(
                np.abs(
                    conditions["SHAM_4"]["scores"]
                    - conditions["FREE"]["scores"]
                )
            )
        ),
        "alpha1_free_max_score_difference": float(
            np.max(
                np.abs(
                    conditions["ALPHA_1.00"]["scores"]
                    - conditions["FREE"]["scores"]
                )
            )
        ),
        "physical_replay_max_state_error": float(
            physics["replay_max_state_error"][0]
            if "replay_max_state_error" in physics
            else 0.0
        ),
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
    run_dir = RUN_ROOT / "agent_b" / args.run_id
    if args.cohort == "confirmation":
        run_dir = run_dir / f"seed{args.planner_seed}"
    ensure_dir(run_dir)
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
    device = torch.device("cuda")
    model = load_model(device)
    image_tf = image_transform()
    started = time.perf_counter()
    summaries = []
    for context_index in selected:
        row_path = output_dir / f"context_{context_index:03d}_conditions.csv"
        if row_path.exists():
            print(json.dumps({"context_index": context_index, "status": "cached"}), flush=True)
            continue
        summary = run_context(
            model,
            context_index,
            scenarios[context_index],
            physics_dir,
            output_dir,
            image_tf,
        )
        summaries.append(summary)
        print(json.dumps(summary), flush=True)

    complete = sorted(output_dir.glob("context_*_conditions.csv"))
    if len(complete) != len(indices):
        write_json_new(
            run_dir / "partial_status.json",
            {
                "complete_contexts": len(complete),
                "total_contexts": len(indices),
                "cohort": args.cohort,
                "planner_seed": args.planner_seed,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        return 0
    time_frame = pd.concat(
        [
            pd.read_csv(path)
            for path in sorted(output_dir.glob("context_*_time.csv"))
        ],
        ignore_index=True,
    )
    condition_frame = pd.concat(
        [
            pd.read_csv(path)
            for path in sorted(output_dir.glob("context_*_conditions.csv"))
        ],
        ignore_index=True,
    )
    time_frame.to_csv(
        guard_write(run_dir / "time_resolved_errors.csv"), index=False
    )
    condition_frame.to_csv(
        guard_write(run_dir / "historical_interventions.csv"), index=False
    )
    write_json_new(
        run_dir / "summary.json",
        {
            "classification": "NATIVE_LEWM_HISTORY_DIAGNOSTIC",
            "cohort": args.cohort,
            "planner_seed": args.planner_seed,
            "checkpoint_sha256": sha256(CHECKPOINT / "weights.pt"),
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
            "model_steps": 5,
            "history_length": 3,
            "environment_steps_per_model_step": 5,
            "conditions": sorted(condition_frame.condition.unique()),
            "max_sham_free_score_difference": float(
                max(row["sham_free_max_score_difference"] for row in summaries)
                if summaries
                else 0.0
            ),
            "max_alpha1_free_score_difference": float(
                max(
                    row["alpha1_free_max_score_difference"]
                    for row in summaries
                )
                if summaries
                else 0.0
            ),
            "elapsed_seconds": time.perf_counter() - started,
        },
    )
    print(json.dumps({"contexts": len(indices), "run_dir": str(run_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
