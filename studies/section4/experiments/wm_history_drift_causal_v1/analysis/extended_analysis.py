"""Mechanism-specific summaries for development and confirmation runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RNG_SEED = 20261126
BOOTSTRAPS = 20000


def load_conditions(run_dir):
    frame = pd.read_csv(run_dir / "historical_interventions.csv")
    frame["selected_success"] = frame.selected_success.astype(bool)
    if "planner_seed" not in frame:
        frame["planner_seed"] = 0
    if "coverage" not in frame:
        frame["coverage"] = frame.successful_candidates.fillna(0) > 0
    return frame


def load_time(run_dir):
    frame = pd.read_csv(run_dir / "time_resolved_errors.csv")
    if "planner_seed" not in frame:
        frame["planner_seed"] = 0
    return frame


def cluster_ci(frame, value, cluster="original_demo_id", seed=RNG_SEED):
    values = frame[[cluster, value]].dropna()
    if values.empty:
        return math.nan, math.nan, math.nan, 0
    per_parent = values.groupby(cluster, sort=False)[value].mean().to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.choice(
        per_parent, (BOOTSTRAPS, len(per_parent)), replace=True
    ).mean(axis=1)
    return (
        float(per_parent.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
        int(len(per_parent)),
    )


def paired_effect(frame, target, reference, subset=None):
    work = frame[frame.condition.isin((target, reference))].copy()
    if subset is not None:
        work = work[work.apply(subset, axis=1)]
    keys = ["context_index", "planner_seed", "original_demo_id"]
    target_frame = work[work.condition == target][
        keys + ["selected_success"]
    ].rename(columns={"selected_success": "target"})
    reference_frame = work[work.condition == reference][
        keys + ["selected_success"]
    ].rename(columns={"selected_success": "reference"})
    joined = target_frame.merge(
        reference_frame, on=keys, how="inner", validate="one_to_one"
    )
    joined["difference"] = (
        joined.target.astype(int) - joined.reference.astype(int)
    )
    point, low, high, clusters = cluster_ci(joined, "difference")
    return {
        "target": target,
        "reference": reference,
        "n_observations": int(len(joined)),
        "n_parent_clusters": clusters,
        "target_rate": float(joined.target.mean()),
        "reference_rate": float(joined.reference.mean()),
        "paired_difference": point,
        "ci95_low": low,
        "ci95_high": high,
        "fix": int(
            ((~joined.reference.astype(bool)) & joined.target.astype(bool)).sum()
        ),
        "break": int(
            (joined.reference.astype(bool) & (~joined.target.astype(bool))).sum()
        ),
        "tie": int((joined.target == joined.reference).sum()),
    }


def ensemble_effect(frame, conditions, reference):
    keys = ["context_index", "planner_seed", "original_demo_id"]
    work = frame[frame.condition.isin([*conditions, reference])].copy()
    work["series"] = np.where(
        work.condition == reference, "reference", "target"
    )
    context_mean = (
        work.groupby(keys + ["series"], sort=False)
        .selected_success.mean()
        .unstack("series")
        .reset_index()
    )
    if "target" not in context_mean or "reference" not in context_mean:
        raise AssertionError("ensemble contrast is missing one arm")
    context_mean["difference"] = (
        context_mean.target.astype(float)
        - context_mean.reference.astype(float)
    )
    point, low, high, clusters = cluster_ci(context_mean, "difference")
    return {
        "target": "+".join(conditions),
        "reference": reference,
        "n_observations": int(len(context_mean)),
        "n_parent_clusters": clusters,
        "target_rate": float(context_mean.target.mean()),
        "reference_rate": float(context_mean.reference.mean()),
        "paired_difference": point,
        "ci95_low": low,
        "ci95_high": high,
        "fix": None,
        "break": None,
        "tie": None,
    }


def condition_summary(model, frame):
    rows = []
    for condition, group in frame.groupby("condition", sort=True):
        point, low, high, clusters = cluster_ci(group, "selected_success")
        rows.append(
            {
                "model": model,
                "condition": condition,
                "n_observations": len(group),
                "n_parent_clusters": clusters,
                "success_rate": point,
                "ci95_low": low,
                "ci95_high": high,
                "best_rank_mean": float(
                    pd.to_numeric(
                        group.best_success_rank, errors="coerce"
                    ).mean()
                ),
                "margin_regret_mean": float(
                    pd.to_numeric(
                        group.margin_regret, errors="coerce"
                    ).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def event_time_analysis(model, frame):
    work = frame.copy()
    work["event_step"] = np.where(
        work.first_contact_step > 0,
        np.ceil(work.first_contact_step / 5).astype(int),
        -1,
    )
    work["event_window"] = (
        (work.event_step > 0)
        & (work.model_step == work.event_step)
    )
    work["delta"] = work.free_mse - work.teacher_one_step_mse
    by_window = (
        work.groupby(
            [
                "model_step",
                "context_index",
                "planner_seed",
                "original_demo_id",
                "event_window",
            ],
            sort=False,
        )
        .free_mse.mean()
        .rename("mean_free_mse")
        .reset_index()
    )
    rows = []
    for (step, ctx, seed, parent), group in by_window.groupby(
        ["model_step", "context_index", "planner_seed", "original_demo_id"]
    ):
        event = group[group.event_window]
        control = group[~group.event_window]
        if len(event) == 0 or len(control) == 0:
            continue
        rows.append(
            {
                "model": model,
                "model_step": int(step),
                "context_index": int(ctx),
                "planner_seed": int(seed),
                "original_demo_id": int(parent),
                "event_minus_no_event_free_mse": float(
                    event.mean_free_mse.iloc[0]
                    - control.mean_free_mse.iloc[0]
                ),
            }
        )
    paired = pd.DataFrame(rows)
    summary = []
    for (name, step), group in paired.groupby(["model", "model_step"]):
        point, low, high, clusters = cluster_ci(
            group, "event_minus_no_event_free_mse"
        )
        summary.append(
            {
                "model": name,
                "model_step": int(step),
                "n_contexts": len(group),
                "n_parent_clusters": clusters,
                "event_minus_no_event_free_mse": point,
                "ci95_low": low,
                "ci95_high": high,
            }
        )
    return pd.DataFrame(summary), paired


def event_intervention_analysis(model, conditions, time):
    rows = []
    free = conditions[conditions.condition == "FREE"][
        [
            "context_index",
            "planner_seed",
            "original_demo_id",
            "selected_index",
        ]
    ].rename(columns={"selected_index": "free_selected_index"})
    for k in (1, 2, 3, 4):
        effect = paired_effect(conditions, f"RESET_{k}", f"SHAM_{k}")
        work = conditions[
            conditions.condition.isin(
                [f"RESET_{k}", f"SHAM_{k}"]
            )
        ].copy()
        target = work[work.condition == f"RESET_{k}"][
            [
                "context_index",
                "planner_seed",
                "original_demo_id",
                "selected_success",
            ]
        ].rename(columns={"selected_success": "reset_success"})
        reference = work[work.condition == f"SHAM_{k}"][
            [
                "context_index",
                "planner_seed",
                "original_demo_id",
                "selected_success",
            ]
        ].rename(columns={"selected_success": "sham_success"})
        joined = target.merge(
            reference,
            on=["context_index", "planner_seed", "original_demo_id"],
            validate="one_to_one",
        ).merge(
            free,
            on=["context_index", "planner_seed", "original_demo_id"],
            validate="one_to_one",
        )
        observed = time[time.model_step == k][
            [
                "context_index",
                "planner_seed",
                "candidate_index",
                "contact_in_blocks",
            ]
        ].rename(columns={"candidate_index": "free_selected_index"})
        joined = joined.merge(
            observed,
            on=[
                "context_index",
                "planner_seed",
                "free_selected_index",
            ],
            validate="one_to_one",
        )
        joined["difference"] = (
            joined.reset_success.astype(int)
            - joined.sham_success.astype(int)
        )
        for label, mask in (
            ("all", np.ones(len(joined), dtype=bool)),
            ("contact_before_k", joined.contact_in_blocks > 0),
            ("no_contact_before_k", joined.contact_in_blocks == 0),
        ):
            subset = joined[mask]
            point, low, high, clusters = cluster_ci(subset, "difference")
            rows.append(
                {
                    "model": model,
                    "reset_point": k,
                    "subset": label,
                    "n_contexts": len(subset),
                    "n_parent_clusters": clusters,
                    "paired_difference": point,
                    "ci95_low": low,
                    "ci95_high": high,
                    "fix": int(
                        (
                            (~subset.sham_success.astype(bool))
                            & subset.reset_success.astype(bool)
                        ).sum()
                    ),
                    "break": int(
                        (
                            subset.sham_success.astype(bool)
                            & (~subset.reset_success.astype(bool))
                        ).sum()
                    ),
                }
            )
    return pd.DataFrame(rows)


def score_correlations(model, run_dir):
    rows = []
    for path in sorted((run_dir / "contexts").glob("*_scores.npz")):
        payload = np.load(path, allow_pickle=False)
        for reference, target in (
            ("TRUE", "FREE"),
            ("TRUE", "ONE_STEP"),
            ("FREE", "SHAM_4"),
            ("FREE", "SLOT_4"),
        ):
            rho = spearmanr(
                payload[f"score_{reference}"],
                payload[f"score_{target}"],
            ).statistic
            rows.append(
                {
                    "model": model,
                    "context_file": path.name,
                    "reference": reference,
                    "target": target,
                    "spearman": float(rho),
                }
            )
    return pd.DataFrame(rows)


def mechanism_summary(model, conditions):
    keys = [
        ("RESET_4", "SHAM_4"),
        ("SLOT_4", "SLOT_NONE"),
        ("SLOT_234", "SLOT_NONE"),
        ("ALPHA_0.50", "ALPHA_1.00"),
        ("ONE_STEP", "TRUE"),
    ]
    result = {
        f"{target}_minus_{reference}": {
            "paired_difference": float(
                paired_effect(conditions, target, reference)[
                    "paired_difference"
                ]
            ),
            "ci95": [
                float(
                    paired_effect(conditions, target, reference)["ci95_low"]
                ),
                float(
                    paired_effect(conditions, target, reference)["ci95_high"]
                ),
            ],
            "fix_break": [
                int(paired_effect(conditions, target, reference)["fix"]),
                int(paired_effect(conditions, target, reference)["break"]),
            ],
        }
        for target, reference in keys
        if target in set(conditions.condition)
        and reference in set(conditions.condition)
    }
    for label, prefix in (
        ("STRUCT_COMMON", "STRUCT_COMMON_"),
        ("STRUCT_INDEPENDENT", "STRUCT_INDEPENDENT_"),
        ("STRUCT_ALL", "STRUCT_"),
    ):
        selected = [
            value
            for value in sorted(conditions.condition.unique())
            if value.startswith(prefix)
        ]
        if selected:
            effect = ensemble_effect(conditions, selected, "FREE")
            result[f"{label}_mean_minus_FREE"] = {
                "paired_difference": effect["paired_difference"],
                "ci95": [effect["ci95_low"], effect["ci95_high"]],
                "fix_break": None,
            }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-run", type=Path)
    parser.add_argument("--dino-run", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    effects = []
    event_time = []
    event_pairs = []
    event_interventions = []
    correlations = []
    compensation = []
    result = {}
    for model, run_dir in (
        ("Native", args.native_run),
        ("DINO", args.dino_run),
    ):
        if run_dir is None or not (
            run_dir / "historical_interventions.csv"
        ).exists():
            result[model] = {"status": "BLOCKED"}
            continue
        conditions = load_conditions(run_dir)
        time = load_time(run_dir)
        summaries.append(condition_summary(model, conditions))
        model_effects = []
        for condition in sorted(conditions.condition.unique()):
            if condition == "FREE":
                continue
            model_effects.append(
                {"model": model, **paired_effect(conditions, condition, "FREE")}
            )
        model_effects = pd.DataFrame(model_effects)
        effects.append(model_effects)
        time_summary, paired = event_time_analysis(model, time)
        event_time.append(time_summary)
        event_pairs.append(paired)
        event_interventions.append(
            event_intervention_analysis(model, conditions, time)
        )
        correlations.append(score_correlations(model, run_dir))
        pivot = conditions.pivot(
            index=["context_index", "planner_seed", "original_demo_id"],
            columns="condition",
            values="selected_success",
        ).astype(bool)
        compensation.append(
            {
                "model": model,
                "TRUE_success_FREE_fail": int(
                    (pivot.TRUE & ~pivot.FREE).sum()
                ),
                "TRUE_fail_FREE_success": int(
                    (~pivot.TRUE & pivot.FREE).sum()
                ),
                "TRUE_success_ONE_STEP_fail": int(
                    (pivot.TRUE & ~pivot.ONE_STEP).sum()
                ),
                "TRUE_fail_ONE_STEP_success": int(
                    (~pivot.TRUE & pivot.ONE_STEP).sum()
                ),
                "TRUE_success": int(pivot.TRUE.sum()),
                "FREE_success": int(pivot.FREE.sum()),
                "ONE_STEP_success": int(pivot.ONE_STEP.sum()),
            }
        )
        result[model] = {
            "status": "OK",
            "conditions": int(len(conditions)),
            "contexts": int(conditions.context_index.nunique()),
            "parents": int(conditions.original_demo_id.nunique()),
            **mechanism_summary(model, conditions),
        }
    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(
            args.output_dir / "extended_condition_summary.csv", index=False
        )
        pd.concat(effects, ignore_index=True).to_csv(
            args.output_dir / "extended_paired_effects.csv", index=False
        )
    if event_time:
        pd.concat(event_time, ignore_index=True).to_csv(
            args.output_dir / "event_time_summary.csv", index=False
        )
        pd.concat(event_pairs, ignore_index=True).to_csv(
            args.output_dir / "event_time_pairs.csv", index=False
        )
        pd.concat(event_interventions, ignore_index=True).to_csv(
            args.output_dir / "event_interventions.csv", index=False
        )
        pd.concat(correlations, ignore_index=True).to_csv(
            args.output_dir / "rank_correlations.csv", index=False
        )
        pd.DataFrame(compensation).to_csv(
            args.output_dir / "compensation_counts.csv", index=False
        )
    (args.output_dir / "mechanism_results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
