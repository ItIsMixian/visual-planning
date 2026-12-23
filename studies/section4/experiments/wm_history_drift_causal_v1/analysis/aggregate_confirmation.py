"""Aggregate new-window confirmation runs with parent-cluster bootstrap."""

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
    ensure_dir,
    guard_read,
    guard_write,
    write_json_new,
)


BOOTSTRAPS = 5000
RNG_SEED = 20261126


def load_run(path: Path, model: str, planner_seed: int) -> pd.DataFrame:
    frame = pd.read_csv(guard_read(path))
    frame["condition"] = frame["condition"].str.replace(
        r"^SLOT_t4_", "SLOT_", regex=True
    )
    frame["selected_success"] = frame["selected_success"].astype(bool)
    if "coverage" not in frame:
        if "successful_candidates" in frame:
            frame["coverage"] = (
                pd.to_numeric(frame["successful_candidates"], errors="coerce")
                .fillna(0)
                > 0
            ).astype(int)
        else:
            frame["coverage"] = np.nan
    frame["model"] = model
    frame["planner_seed"] = int(planner_seed)
    return frame


def cluster_mean_interval(
    frame: pd.DataFrame,
    value: str,
    cluster: str,
    seed: int,
) -> tuple[float, float, float, int]:
    work = frame[[cluster, value]].dropna()
    grouped = work.groupby(cluster, sort=False)[value].mean()
    values = grouped.to_numpy(dtype=float)
    if len(values) == 0:
        return math.nan, math.nan, math.nan, 0
    rng = np.random.default_rng(seed)
    draws = rng.choice(
        values, size=(BOOTSTRAPS, len(values)), replace=True
    ).mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
        int(len(values)),
    )


def condition_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, condition), group in frame.groupby(
        ["model", "condition"], sort=True
    ):
        point, low, high, n_parents = cluster_mean_interval(
            group, "selected_success", "original_demo_id", RNG_SEED
        )
        rows.append(
            {
                "model": model,
                "condition": condition,
                "condition_family": group.condition_family.iloc[0],
                "n_scene_seeds": len(group),
                "n_parents": n_parents,
                "selected_success_parent_equal": point,
                "ci95_low": low,
                "ci95_high": high,
                "selected_success_scene_seed": float(
                    group.selected_success.mean()
                ),
                "mean_best_success_rank": float(
                    group.get("best_success_rank", pd.Series(dtype=float))
                    .astype(float)
                    .mean()
                ),
                "mean_margin_regret": float(
                    group.get("margin_regret", pd.Series(dtype=float))
                    .astype(float)
                    .mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def paired_effect(
    model_frame: pd.DataFrame,
    target: str,
    reference: str,
    subset: str,
    seed: int,
) -> dict:
    work = model_frame.copy()
    if subset != "all":
        if subset == "coverage":
            work = work[work.coverage == 1]
        else:
            # Conditional groups use the native P/E cell of the same model and
            # same planner seed.  They are predictive labels, not ground truth.
            expected = work[work.condition.isin([target, reference])]
            if target not in {"FREE", "TRUE"} and reference not in {"FREE", "TRUE"}:
                labels = work[work.condition.isin(["FREE", "TRUE"])]
            else:
                labels = expected
            index = [
                "model",
                "context_index",
                "planner_seed",
                "original_demo_id",
            ]
            free = (
                labels[labels.condition == "FREE"]
                .set_index(index)[["selected_success", "coverage"]]
                .rename(
                    columns={
                        "selected_success": "free_success",
                        "coverage": "free_coverage",
                    }
                )
            )
            true = (
                labels[labels.condition == "TRUE"]
                .set_index(index)[["selected_success", "coverage"]]
                .rename(
                    columns={
                        "selected_success": "true_success",
                        "coverage": "true_coverage",
                    }
                )
            )
            labels = pd.concat([free, true], axis=1).reset_index()
            for column in ("free_success", "true_success"):
                labels[column] = (
                    labels[column].fillna(False).astype(bool)
                )
            if subset == "p_fail_e_success":
                keep = (~labels.free_success) & labels.true_success
            elif subset == "p_success_e_fail":
                keep = labels.free_success & (~labels.true_success)
            elif subset == "common_success":
                keep = labels.free_success & labels.true_success
            elif subset == "both_fail_with_coverage":
                keep = (~labels.free_success) & (~labels.true_success)
            elif subset == "coverage_negative":
                keep = (labels.free_coverage == 0) & (
                    labels.true_coverage == 0
                )
            else:
                raise ValueError(subset)
            keys = labels.loc[keep, index]
            work = work.merge(keys, on=index, how="inner")
    target_rows = (
        work[work.condition == target]
        .set_index(
            [
                "model",
                "context_index",
                "planner_seed",
                "original_demo_id",
            ]
        )[
            "selected_success"
        ]
        .rename("target_success")
    )
    reference_rows = (
        work[work.condition == reference]
        .set_index(
            [
                "model",
                "context_index",
                "planner_seed",
                "original_demo_id",
            ]
        )[
            "selected_success"
        ]
        .rename("reference_success")
    )
    paired = pd.concat([target_rows, reference_rows], axis=1).reset_index()
    paired = paired.dropna()
    paired["target_success"] = paired.target_success.astype(bool)
    paired["reference_success"] = paired.reference_success.astype(bool)
    paired["difference"] = (
        paired.target_success.astype(int)
        - paired.reference_success.astype(int)
    )
    # Parent-equal bootstrap: average paired decisions over seeds and scenes
    # sharing an original demo before resampling parents.
    clusters = (
        paired.groupby("original_demo_id", sort=False)["difference"].mean()
    )
    values = clusters.to_numpy(dtype=float)
    if len(values):
        rng = np.random.default_rng(seed)
        draws = rng.choice(
            values, size=(BOOTSTRAPS, len(values)), replace=True
        ).mean(axis=1)
        low, high = np.quantile(draws, [0.025, 0.975])
        point = float(values.mean())
        observed = abs(point)
        signs = np.random.default_rng(seed + 1).choice(
            [-1.0, 1.0], size=(BOOTSTRAPS, len(values))
        )
        null_draws = np.abs((values[None, :] * signs).mean(axis=1))
        p_value = float(
            (np.sum(null_draws >= observed - 1e-15) + 1)
            / (BOOTSTRAPS + 1)
        )
    else:
        point = low = high = math.nan
        p_value = math.nan
    fixes = int(
        ((~paired.reference_success) & paired.target_success).sum()
    )
    breaks = int(
        (paired.reference_success & (~paired.target_success)).sum()
    )
    return {
        "target": target,
        "reference": reference,
        "subset": subset,
        "n_scene_seeds": int(len(paired)),
        "n_parents": int(paired.original_demo_id.nunique()),
        "target_success": float(paired.target_success.mean())
        if len(paired)
        else math.nan,
        "reference_success": float(paired.reference_success.mean())
        if len(paired)
        else math.nan,
        "paired_difference_parent_equal": point,
        "ci95_low": float(low) if len(values) else math.nan,
        "ci95_high": float(high) if len(values) else math.nan,
        "p_signflip": p_value,
        "fix": fixes,
        "break": breaks,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-dir", type=Path, action="append", default=[])
    parser.add_argument("--dino-dir", type=Path, action="append", default=[])
    parser.add_argument("--output-id", default="confirm_v1")
    parser.add_argument("--out-dir", type=Path, default=REPORT_ROOT / "analysis")
    args = parser.parse_args()
    ensure_dir(args.out_dir)
    frames = []
    for model, directories in (("Native", args.native_dir), ("DINO", args.dino_dir)):
        for directory in directories:
            manifest = json.loads(
                guard_read(directory / "summary.json").read_text(encoding="utf-8")
            )
            seed = int(manifest.get("planner_seed", 42))
            csv = directory / "historical_interventions.csv"
            frames.append(load_run(csv, model, seed))
    if not frames:
        raise ValueError("no confirmation runs")
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows.to_csv(
        guard_write(args.out_dir / f"confirmation_all_conditions_{args.output_id}.csv"),
        index=False,
    )
    summary = condition_summary(all_rows)
    summary.to_csv(
        guard_write(args.out_dir / f"confirmation_condition_summary_{args.output_id}.csv"),
        index=False,
    )
    comparisons = [
        ("RESET_4", "SHAM_4"),
        ("RESET_4", "FREE"),
        ("RESET_4", "TRUE"),
        ("TRUE", "FREE"),
        ("ONE_STEP", "FREE"),
        ("SLOT_4", "SLOT_NONE"),
        ("SLOT_234", "SLOT_NONE"),
        ("SLOT_234", "SLOT_4"),
        ("ALPHA_0.00", "FREE"),
        ("ALPHA_0.00", "ALPHA_0.50"),
    ]
    subsets = [
        "all",
        "coverage",
        "p_fail_e_success",
        "p_success_e_fail",
        "common_success",
        "both_fail_with_coverage",
        "coverage_negative",
    ]
    effects = []
    for model, group in all_rows.groupby("model"):
        for target, reference in comparisons:
            for subset in subsets:
                effects.append(
                    {
                        "model": model,
                        **paired_effect(group, target, reference, subset, RNG_SEED),
                    }
                )
    effect_frame = pd.DataFrame(effects)
    effect_frame.to_csv(
        guard_write(args.out_dir / f"confirmation_paired_effects_{args.output_id}.csv"),
        index=False,
    )
    primary_pairs = {
        ("RESET_4", "SHAM_4"),
        ("ONE_STEP", "FREE"),
    }
    primary = effect_frame[
        (effect_frame.subset == "all")
        & effect_frame.apply(
            lambda row: (row.target, row.reference) in primary_pairs,
            axis=1,
        )
    ].copy()
    holm_rows = []
    for model, group in primary.groupby("model"):
        ordered = group.sort_values("p_signflip").reset_index(drop=True)
        m = len(ordered)
        adjusted = []
        running = 0.0
        for index, p_value in enumerate(ordered.p_signflip):
            value = min(1.0, float(p_value) * (m - index))
            running = max(running, value)
            adjusted.append(running)
        for row, p_holm in zip(
            ordered.to_dict("records"), adjusted
        ):
            holm_rows.append(
                {
                    "model": model,
                    "target": row["target"],
                    "reference": row["reference"],
                    "difference": row["paired_difference_parent_equal"],
                    "ci95_low": row["ci95_low"],
                    "ci95_high": row["ci95_high"],
                    "p_signflip": row["p_signflip"],
                    "p_holm": p_holm,
                }
            )
    pd.DataFrame(holm_rows).to_csv(
        guard_write(
            args.out_dir / f"confirmation_primary_holm_{args.output_id}.csv"
        ),
        index=False,
    )
    write_json_new(
        args.out_dir / f"confirmation_status_{args.output_id}.json",
        {
            "classification": "FROZEN_NEW_WINDOW_CONFIRMATION",
            "models": sorted(all_rows.model.unique().tolist()),
            "planner_seeds": sorted(
                int(value) for value in all_rows.planner_seed.unique()
            ),
            "scene_seed_rows": int(len(all_rows)),
            "parent_clusters": int(all_rows.original_demo_id.nunique()),
            "bootstrap_repeats": BOOTSTRAPS,
        },
    )
    print(
        json.dumps(
            {
                "rows": len(all_rows),
                "models": sorted(all_rows.model.unique().tolist()),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
