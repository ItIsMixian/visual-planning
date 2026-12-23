#!/usr/bin/env python3
"""Independent raw-data audit of the PushT history-drift confirmation."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


AUDIT_ROOT = Path(__file__).resolve().parents[2]
WM_ROOT = Path(
    os.environ["SECTION4_RESEARCH_ROOT"] + "/ASID_ideaB_value_v1/.agent_safety/worktrees/"
    "wm_history_drift_causal_v1"
)
OUT = (
    AUDIT_ROOT
    / "reports/historical_science_audit_20261212/round2/"
    "pusht_drift_raw_v1"
)
BOOTSTRAPS = 5000
RNG_SEED = 20261126

sys.path.insert(0, str(AUDIT_ROOT / ".agent_safety"))
from path_guard import assert_safe_path  # noqa: E402


def guarded_write(path: Path) -> Path:
    target = Path(assert_safe_path(path, "create"))
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def load_raw() -> pd.DataFrame:
    frames = []
    specs = []
    for model, base in (
        ("Native", "agent_b/confirm_native_v5"),
        ("DINO", "agent_c/confirm_dino_v2"),
    ):
        for seed in (42, 43, 44):
            path = (
                WM_ROOT
                / "runs/wm_history_drift_causal_v1"
                / base
                / f"seed{seed}"
                / "historical_interventions.csv"
            )
            frame = pd.read_csv(path)
            frame["model"] = model
            frame["planner_seed"] = seed
            frame["source_path"] = str(path)
            frames.append(frame)
            specs.append(str(path))
    return pd.concat(frames, ignore_index=True), specs


def paired_effect(
    raw: pd.DataFrame,
    model: str,
    bootstraps: int,
    seed: int,
) -> dict[str, Any]:
    work = raw[
        (raw["model"] == model)
        & raw["condition"].isin(["RESET_4", "SHAM_4"])
    ][
        [
            "context_index",
            "original_demo_id",
            "planner_seed",
            "condition",
            "selected_success",
        ]
    ].copy()
    target = (
        work[work.condition == "RESET_4"]
        .set_index(["context_index", "original_demo_id", "planner_seed"])[
            "selected_success"
        ]
        .astype(bool)
        .rename("target")
    )
    reference = (
        work[work.condition == "SHAM_4"]
        .set_index(["context_index", "original_demo_id", "planner_seed"])[
            "selected_success"
        ]
        .astype(bool)
        .rename("reference")
    )
    paired = pd.concat([target, reference], axis=1).dropna().reset_index()
    if len(paired) != 255:
        raise AssertionError((model, len(paired)))
    paired["difference"] = (
        paired.target.astype(int) - paired.reference.astype(int)
    )
    clusters = paired.groupby("original_demo_id", sort=False)["difference"].mean()
    values = clusters.to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(
        values, size=(bootstraps, len(values)), replace=True
    ).mean(axis=1)
    estimate = float(values.mean())
    low, high = np.quantile(draws, [0.025, 0.975]).tolist()
    sign_rng = np.random.default_rng(seed + 1)
    signs = sign_rng.choice(
        [-1.0, 1.0], size=(bootstraps, len(values))
    )
    null = np.abs((values[None, :] * signs).mean(axis=1))
    p_value = float(
        (np.sum(null >= abs(estimate) - 1e-15) + 1)
        / (bootstraps + 1)
    )
    fix = int(
        ((~paired.reference.astype(bool)) & paired.target.astype(bool)).sum()
    )
    broken = int(
        (paired.reference.astype(bool) & (~paired.target.astype(bool))).sum()
    )
    return {
        "model": model,
        "n_scene_seeds": int(len(paired)),
        "n_parents": int(len(values)),
        "target_success_scene_seed": float(paired.target.mean()),
        "reference_success_scene_seed": float(paired.reference.mean()),
        "paired_difference_parent_equal": estimate,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_signflip": p_value,
        "p_holm_by_two_primary_tests": min(1.0, 2.0 * p_value),
        "fix": fix,
        "break": broken,
        "tie": int(len(paired) - fix - broken),
        "bootstrap_repeats": bootstraps,
        "statistical_seed": seed,
    }


def verify_physics_cache(raw: pd.DataFrame) -> dict[str, Any]:
    checks = []
    for model in ("Native", "DINO"):
        frame = raw[raw.model == model]
        for seed in (42, 43, 44):
            seed_frame = frame[frame.planner_seed == seed]
            for context in range(85):
                path = (
                    WM_ROOT
                    / "runs/wm_history_drift_causal_v1/shared/"
                    f"confirm_physics_v3/seed{seed}/context_{context:03d}.npz"
                )
                arrays = np.load(path, allow_pickle=False)
                success = np.asarray(arrays["endpoint_success"], dtype=bool)
                selected = seed_frame[
                    seed_frame.context_index == context
                ][["condition", "selected_index", "selected_success"]]
                mismatches = 0
                for row in selected.to_dict("records"):
                    expected = bool(success[int(row["selected_index"])])
                    mismatches += int(expected != bool(row["selected_success"]))
                checks.append(
                    {
                        "model": model,
                        "planner_seed": seed,
                        "context_index": context,
                        "candidate_count": int(len(success)),
                        "successful_candidate_count": int(success.sum()),
                        "selected_success_mismatches": mismatches,
                        "actions_physical_shape": list(
                            np.asarray(arrays["actions_physical"]).shape
                        ),
                    }
                )
    return {
        "contexts_checked": len(checks),
        "selected_success_mismatches": int(
            sum(row["selected_success_mismatches"] for row in checks)
        ),
        "candidate_counts": sorted(
            set(row["candidate_count"] for row in checks)
        ),
        "records": checks,
    }


def compare_reported(effect: dict[str, Any]) -> dict[str, Any]:
    reported = pd.read_csv(
        WM_ROOT
        / "reports/wm_history_drift_causal_v1/analysis/"
        "confirmation_paired_effects_confirm_v4.csv"
    )
    row = reported[
        (reported.model == effect["model"])
        & (reported.target == "RESET_4")
        & (reported.reference == "SHAM_4")
        & (reported.subset == "all")
    ].iloc[0]
    return {
        "reported_paired_difference": float(
            row["paired_difference_parent_equal"]
        ),
        "recomputed_minus_reported_difference": float(
            effect["paired_difference_parent_equal"]
            - row["paired_difference_parent_equal"]
        ),
        "reported_ci": [
            float(row["ci95_low"]),
            float(row["ci95_high"]),
        ],
        "reported_p_signflip": float(row["p_signflip"]),
        "recomputed_minus_reported_p": float(
            effect["p_signflip"] - row["p_signflip"]
        ),
        "reported_fix_break": [
            int(row["fix"]),
            int(row["break"]),
        ],
        "recomputed_fix_break": [effect["fix"], effect["break"]],
    }


def render_goal_comparison() -> dict[str, Any]:
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")
    import stable_worldmodel as swm

    batch = json.loads(
        (WM_ROOT / "reports/wm_history_drift_causal_v1/confirm_manifest.json")
        .read_text(encoding="utf-8")
    )
    scene = batch["scenes"][0]
    world = swm.World(
        "swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=50,
        add_pixels=True,
    )
    try:
        world.reset(
            seed=[int(scene["seed"])],
            options=[
                {
                    "state": np.asarray(scene["initial_state"], dtype=np.float64),
                    "goal_state": np.asarray(scene["goal_state"], dtype=np.float64),
                }
            ],
        )
        actual = np.asarray(world.infos["goal"])[0, -1].astype(np.uint8)
        env = world.envs.envs[0].unwrapped
        with_target = bool(env.with_target)
        render_goal = bool(
            env.variation_space["rendering"]["render_goal"].value
        )
        goal_pose = np.asarray(env.goal_pose, dtype=np.float64).tolist()

        old_render = bool(
            env.variation_space["rendering"]["render_goal"].value
        )
        env.variation_space["rendering"]["render_goal"].set_value(0)
        env._set_state(np.asarray(scene["goal_state"], dtype=np.float64))
        env._set_goal_state(np.asarray(scene["goal_state"], dtype=np.float64))
        clean_512 = np.asarray(env.render(), dtype=np.uint8)
        clean = np.asarray(
            Image.fromarray(clean_512).resize((224, 224), Image.BILINEAR),
            dtype=np.uint8,
        )
        env.variation_space["rendering"]["render_goal"].set_value(
            int(old_render)
        )
    finally:
        world.close()

    Image.fromarray(actual).save(guarded_write(OUT / "goal_actual.png"))
    Image.fromarray(clean).save(guarded_write(OUT / "goal_without_overlay.png"))
    difference = np.abs(actual.astype(np.int16) - clean.astype(np.int16))
    return {
        "scene_id": scene["scene_id"],
        "with_target": with_target,
        "render_goal_variation_value": render_goal,
        "fixed_overlay_goal_pose_xyangle": goal_pose,
        "explicit_goal_state": scene["goal_state"],
        "actual_goal_shape": list(actual.shape),
        "clean_goal_shape": list(clean.shape),
        "mean_abs_pixel_difference": float(difference.mean()),
        "max_abs_pixel_difference": int(difference.max()),
        "pixels_different_fraction": float(np.mean(difference > 0)),
        "actual_goal_path": str(OUT / "goal_actual.png"),
        "clean_goal_path": str(OUT / "goal_without_overlay.png"),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    raw, sources = load_raw()
    effects = {
        model: paired_effect(raw, model, BOOTSTRAPS, RNG_SEED)
        for model in ("Native", "DINO")
    }
    sensitivity = {
        model: paired_effect(raw, model, 50000, 20261212)
        for model in ("Native", "DINO")
    }
    physics = verify_physics_cache(raw)
    result = {
        "status": "completed",
        "raw_sources": sources,
        "raw_rows": int(len(raw)),
        "models": effects,
        "independent_statistics_sensitivity_50k": sensitivity,
        "physics_cache_verification": {
            key: value
            for key, value in physics.items()
            if key != "records"
        },
        "reported_comparison": {
            model: compare_reported(effect)
            for model, effect in effects.items()
        },
        "goal_rendering": render_goal_comparison(),
        "semantics": {
            "reset_4": (
                "At model step 4, replace the three-slot history "
                "[2,3,4] with true latents; continue with the fixed candidate "
                "future action block."
            ),
            "sham_4": (
                "Same path rebuilt from free predicted latents; identical "
                "future candidate actions and candidate pool."
            ),
            "history_to_environment_time": (
                "Model step 4 corresponds to environment step 20; the "
                "candidate block then spans environment actions 21-25."
            ),
            "future_information": (
                "No real future observation is supplied. RESET is privileged "
                "historical truth through the current planning step; future "
                "candidate actions are explicit inputs."
            ),
            "candidate_pool": (
                "One shared 62-candidate first-plan pool is reused for every "
                "history condition within a scene and planner seed."
            ),
            "normalization": (
                "Fixed candidate physical actions are normalized by the "
                "model-specific checkpoint scaler; success labels come from "
                "their fixed physical replay."
            ),
        },
    }
    guarded_write(OUT / "pusht_drift_recomputed.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "raw_rows": len(raw),
                "effects": effects,
                "sensitivity_50k": sensitivity,
                "physics_selected_success_mismatches": physics[
                    "selected_success_mismatches"
                ],
                "goal_rendering": {
                    key: result["goal_rendering"][key]
                    for key in (
                        "with_target",
                        "render_goal_variation_value",
                        "fixed_overlay_goal_pose_xyangle",
                        "mean_abs_pixel_difference",
                        "pixels_different_fraction",
                    )
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
