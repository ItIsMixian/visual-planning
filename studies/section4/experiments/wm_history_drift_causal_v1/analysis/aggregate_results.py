"""Aggregate development and confirmation diagnostics with parent clustering."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve()
EXPERIMENT_ROOT = THIS.parents[1]
sys.path.insert(0, str(EXPERIMENT_ROOT))

from common import (  # noqa: E402
    REPORT_ROOT,
    RUN_ROOT,
    ensure_dir,
    guard_read,
    guard_write,
    write_json_new,
)


OUT = REPORT_ROOT / "analysis"
RNG_SEED = 20261126
BOOTSTRAPS = 2000


def load_conditions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(guard_read(path))
    required = {
        "context_index",
        "original_demo_id",
        "condition",
        "selected_success",
    }
    missing = required - set(frame)
    if missing:
        raise AssertionError(f"{path}: missing columns {sorted(missing)}")
    frame = frame.copy()
    # Keep the final-prefix (t4) view as the common primary slot family;
    # t2/t3 and raw names remain in the full condition table for exploration.
    frame["condition"] = frame["condition"].str.replace(
        r"^SLOT_t4_", "SLOT_", regex=True
    )
    frame["selected_success"] = frame["selected_success"].astype(bool)
    if "coverage" not in frame:
        if "successful_candidates" in frame:
            frame["coverage"] = (
                pd.to_numeric(
                    frame["successful_candidates"], errors="coerce"
                ).fillna(0)
                > 0
            ).astype(int)
        else:
            frame["coverage"] = np.nan
    for column in (
        "best_success_rank",
        "margin_regret",
        "selected_minus_best_success_score",
        "sham_free_max_score_difference",
        "physical_replay_max_state_error",
    ):
        if column not in frame:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def load_time(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(guard_read(path))
    frame["endpoint_success"] = frame["endpoint_success"].astype(bool)
    return frame


def cluster_bootstrap(
    frame: pd.DataFrame,
    value: str,
    clusters: str = "original_demo_id",
    seed: int = RNG_SEED,
    repeats: int = BOOTSTRAPS,
) -> tuple[float, float, float, int]:
    values = frame[[clusters, value]].dropna()
    if values.empty:
        return math.nan, math.nan, math.nan, 0
    grouped = values.groupby(clusters, sort=False)[value].mean()
    cluster_values = grouped.to_numpy(dtype=float)
    point = float(cluster_values.mean())
    rng = np.random.default_rng(seed)
    draws = rng.choice(
        cluster_values,
        size=(repeats, len(cluster_values)),
        replace=True,
    ).mean(axis=1)
    return (
        point,
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
        int(len(cluster_values)),
    )


def paired_effect(
    frame: pd.DataFrame,
    target: str,
    reference: str,
    subset: str = "all",
    seed: int = RNG_SEED,
) -> dict:
    both = frame[frame.condition.isin([target, reference])]
    if subset == "coverage":
        both = both[both.coverage == 1]
    target_frame = (
        both[both.condition == target]
        .set_index(["context_index", "original_demo_id"])
        .rename(columns={"selected_success": "target_success"})
    )
    reference_frame = (
        both[both.condition == reference]
        .set_index(["context_index", "original_demo_id"])
        .rename(columns={"selected_success": "reference_success"})
    )
    joined = target_frame[["target_success"]].join(
        reference_frame[["reference_success"]],
        how="inner",
        validate="one_to_one",
    ).reset_index()
    joined["difference"] = (
        joined.target_success.astype(int)
        - joined.reference_success.astype(int)
    )
    point, low, high, n_clusters = cluster_bootstrap(
        joined, "difference", seed=seed
    )
    fixes = int(
        ((~joined.reference_success) & joined.target_success).sum()
    )
    breaks = int(
        (joined.reference_success & (~joined.target_success)).sum()
    )
    ties = int(len(joined) - fixes - breaks)
    return {
        "target": target,
        "reference": reference,
        "subset": subset,
        "n_contexts": int(len(joined)),
        "n_parent_clusters": n_clusters,
        "target_success_rate": (
            float(joined.target_success.mean()) if len(joined) else math.nan
        ),
        "reference_success_rate": (
            float(joined.reference_success.mean()) if len(joined) else math.nan
        ),
        "paired_difference": point,
        "ci95_low": low,
        "ci95_high": high,
        "fix": fixes,
        "break": breaks,
        "tie": ties,
    }


def aggregate_conditions(
    model: str, frame: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for condition, group in frame.groupby("condition", sort=True):
        point, low, high, n_clusters = cluster_bootstrap(
            group, "selected_success"
        )
        rows.append(
            {
                "model": model,
                "condition": condition,
                "condition_family": group["condition_family"].iloc[0],
                "n_contexts": len(group),
                "n_parent_clusters": n_clusters,
                "selected_success": point,
                "ci95_low": low,
                "ci95_high": high,
                "best_success_rank_mean": float(
                    group["best_success_rank"].mean()
                ),
                "margin_regret_mean": float(
                    group["margin_regret"].mean()
                ),
                "sham_free_score_max": float(
                    group["sham_free_max_score_difference"].max()
                ),
                "physical_replay_state_max": float(
                    group["physical_replay_max_state_error"].max()
                ),
            }
        )
    effects = []
    for condition in sorted(frame.condition.unique()):
        if condition == "FREE":
            continue
        effects.append(
            {
                "model": model,
                **paired_effect(frame, condition, "FREE"),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(effects)


def aggregate_time(model: str, frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    work = frame.copy()
    for (model_step, candidate_index), group in work.groupby(
        ["model_step", "candidate_index"], sort=True
    ):
        rows.append(
            {
                "model": model,
                "model_step": int(model_step),
                "candidate_index": int(candidate_index),
                "n_contexts": len(group),
                "mean_free_mse": float(group.free_mse.mean()),
                "mean_teacher_one_step_mse": float(
                    group.teacher_one_step_mse.mean()
                ),
                "free_minus_teacher_mse": float(
                    (group.free_mse - group.teacher_one_step_mse).mean()
                ),
                "fraction_successful_candidates": float(
                    group.endpoint_success.mean()
                ),
                "mean_margin": float(group.margin.mean()),
                "fraction_contact": float(
                    (group.contact_in_blocks > 0).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def aggregate_time_steps(model: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize error and decision-relevant context at each model step."""
    work = frame.copy()
    work["candidate_error_delta"] = (
        work["free_mse"] - work["teacher_one_step_mse"]
    )
    context_step = work.groupby(
        ["original_demo_id", "context_index", "model_step"],
        sort=False,
    ).agg(
        mean_free_mse=("free_mse", "mean"),
        mean_teacher_one_step_mse=("teacher_one_step_mse", "mean"),
        mean_error_delta=("candidate_error_delta", "mean"),
        mean_margin=("margin", "mean"),
        contact_fraction=(
            "contact_in_blocks", lambda values: float((values > 0).mean())
        ),
    ).reset_index()
    rows = []
    for step, group in context_step.groupby("model_step", sort=True):
        rows.append(
            {
                "model": model,
                "model_step": int(step),
                "n_contexts": int(len(group)),
                "n_parent_clusters": int(group.original_demo_id.nunique()),
                "mean_free_mse": float(group.mean_free_mse.mean()),
                "mean_teacher_one_step_mse": float(
                    group.mean_teacher_one_step_mse.mean()
                ),
                "mean_free_minus_teacher_mse": float(
                    group.mean_error_delta.mean()
                ),
                "mean_margin": float(group.mean_margin.mean()),
                "fraction_contexts_in_contact": float(
                    group.contact_fraction.mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def evidence_rows(model: str, frame: pd.DataFrame | None) -> list[dict]:
    rows = []
    if frame is None:
        rows.append(
            {
                "model": model,
                "hypothesis": "not_available",
                "status": "BLOCKED",
                "evidence": "no complete condition table",
                "counterevidence": "NA",
            }
        )
        return rows
    effects = {
        row["target"]: row
        for row in frame.to_dict("records")
    }
    for hypothesis, target, reference, note in (
        (
            "H1_true_one_step_error",
            "ONE_STEP",
            "FREE",
            "teacher-history one-step vs free endpoint ranking",
        ),
        (
            "H2_predicted_history_degradation",
            "RESET_4",
            "SHAM_4",
            "late true-history reset vs matched reconstruction",
        ),
        (
            "H3_latest_vs_window",
            "SLOT_4",
            "SLOT_NONE",
            "latest-slot replacement vs no replacement",
        ),
        (
            "H5_direction_and_timing",
            "ALPHA_0.00",
            "FREE",
            "true-history endpoint of dose path vs free history",
        ),
    ):
        row = effects.get(target)
        if row is None:
            rows.append(
                {
                    "model": model,
                    "hypothesis": hypothesis,
                    "status": "NOT_TESTED",
                    "evidence": note,
                    "counterevidence": "missing target condition",
                }
            )
            continue
        rows.append(
            {
                "model": model,
                "hypothesis": hypothesis,
                "status": "DEVELOPMENT_ONLY",
                "evidence": (
                    f"{target}-{reference}: "
                    f"delta={row['paired_difference']:.4f}, "
                    f"95% CI [{row['ci95_low']:.4f}, "
                    f"{row['ci95_high']:.4f}], "
                    f"fix/break={int(row['fix'])}/{int(row['break'])}"
                ),
                "counterevidence": (
                    "not yet confirmed on new-window CONFIRM; "
                    "no single-mechanism claim"
                ),
            }
        )
    return rows


def write_text(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(path)
    guard_write(path)
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-run", type=Path)
    parser.add_argument("--dino-run", type=Path)
    parser.add_argument("--output-id", default="dev_v1")
    args = parser.parse_args()
    ensure_dir(OUT)
    native_path = (
        args.native_run
        or RUN_ROOT / "agent_b/dev_v1/historical_interventions.csv"
    )
    dino_path = args.dino_run
    native = load_conditions(native_path) if native_path.exists() else None
    dino = load_conditions(dino_path) if dino_path and dino_path.exists() else None
    condition_frames = []
    effect_frames = []
    time_frames = []
    time_step_frames = []
    for name, path, frame in (
        (
            "Native",
            native_path,
            native,
        ),
        ("DINO", dino_path, dino),
    ):
        if frame is None:
            continue
        cond, effects = aggregate_conditions(name, frame)
        condition_frames.append(cond)
        effect_frames.append(effects)
        time_path = path.parent / "time_resolved_errors.csv"
        if time_path.exists():
            time_frame = load_time(time_path)
            time_frames.append(aggregate_time(name, time_frame))
            time_step_frames.append(aggregate_time_steps(name, time_frame))
    if condition_frames:
        pd.concat(condition_frames, ignore_index=True).to_csv(
            guard_write(OUT / f"condition_summary_{args.output_id}.csv"),
            index=False,
        )
        pd.concat(effect_frames, ignore_index=True).to_csv(
            guard_write(OUT / f"paired_effects_{args.output_id}.csv"),
            index=False,
        )
    if time_frames:
        pd.concat(time_frames, ignore_index=True).to_csv(
            guard_write(OUT / f"time_errors_{args.output_id}.csv"),
            index=False,
        )
    if time_step_frames:
        pd.concat(time_step_frames, ignore_index=True).to_csv(
            guard_write(OUT / f"time_step_summary_{args.output_id}.csv"),
            index=False,
        )
    # Recompute per-model evidence rather than pooling effect frames.
    evidence = []
    if native is not None:
        _, native_effects = aggregate_conditions("Native", native)
        evidence.extend(evidence_rows("Native", native_effects))
    if dino is not None:
        _, dino_effects = aggregate_conditions("DINO", dino)
        evidence.extend(evidence_rows("DINO", dino_effects))
    pd.DataFrame(evidence).to_csv(
        guard_write(OUT / f"evidence_table_{args.output_id}.csv"),
        index=False,
    )
    summary = {
        "native_available": native is not None,
        "dino_available": dino is not None,
        "native_path": str(native_path),
        "dino_path": str(dino_path) if dino_path else None,
        "classification": "DEVELOPMENT_AGGREGATE_NOT_CONFIRMATORY",
        "bootstrap_repeats": BOOTSTRAPS,
        "cluster_unit": "original_demo_id",
    }
    write_json_new(OUT / f"analysis_status_{args.output_id}.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
