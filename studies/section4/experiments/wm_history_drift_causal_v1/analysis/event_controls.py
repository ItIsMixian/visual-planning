"""Exploratory event-aligned and time-stratified error controls."""

from __future__ import annotations

import argparse
import json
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


def load_time(path: Path, model: str, planner_seed: int) -> pd.DataFrame:
    frame = pd.read_csv(guard_read(path))
    frame["model"] = model
    frame["planner_seed"] = int(planner_seed)
    return frame


def add_event_flags(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    model_step = work["model_step"].astype(int)
    lo = 5 * (model_step - 1) + 1
    hi = 5 * model_step
    for source, flag in (
        ("first_contact_step", "first_contact_event"),
        ("contact_release_step", "release_event"),
        ("recontact_step", "recontact_event"),
    ):
        values = pd.to_numeric(work[source], errors="coerce")
        work[flag] = values.between(lo, hi, inclusive="both")
    work["any_named_event"] = (
        work.first_contact_event
        | work.release_event
        | work.recontact_event
    )
    work["error_delta"] = work.free_mse - work.teacher_one_step_mse
    return work


def cluster_mean(
    frame: pd.DataFrame,
    value: str,
    cluster: str,
    repeats: int,
    seed: int,
) -> tuple[float, float, float, int]:
    work = frame[[cluster, value]].dropna()
    if work.empty:
        return np.nan, np.nan, np.nan, 0
    grouped = work.groupby(cluster, sort=False)[value].mean()
    values = grouped.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(
        values, size=(repeats, len(values)), replace=True
    ).mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
        int(len(values)),
    )


def event_contrast(
    frame: pd.DataFrame,
    model: str,
    event_column: str,
    outcome: str,
    repeats: int,
) -> dict:
    rows = []
    for (step, success), group in frame.groupby(
        ["model_step", "endpoint_success"], sort=True
    ):
        event = group[group[event_column]]
        control = group[~group[event_column]]
        if event.empty or control.empty:
            continue
        rows.append(
            {
                "model": model,
                "event": event_column,
                "outcome": outcome,
                "model_step": int(step),
                "endpoint_success": bool(success),
                "event_rows": len(event),
                "control_rows": len(control),
                "event_mean": float(event[outcome].mean()),
                "control_mean": float(control[outcome].mean()),
                "difference": float(
                    event[outcome].mean() - control[outcome].mean()
                ),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time", type=Path, action="append", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--planner-seed", type=int, action="append", required=True)
    parser.add_argument("--output-id", default="confirm_v1")
    parser.add_argument("--out-dir", type=Path, default=REPORT_ROOT / "analysis")
    args = parser.parse_args()
    if not (len(args.time) == len(args.model) == len(args.planner_seed)):
        raise ValueError("time/model/planner-seed lengths differ")
    ensure_dir(args.out_dir)
    frames = [
        load_time(path, model, seed)
        for path, model, seed in zip(args.time, args.model, args.planner_seed)
    ]
    frame = pd.concat(frames, ignore_index=True)
    event = add_event_flags(frame)
    records = []
    for model, group in event.groupby("model", sort=True):
        for event_column in (
            "first_contact_event",
            "release_event",
            "recontact_event",
            "any_named_event",
        ):
            for outcome in ("free_mse", "teacher_one_step_mse", "error_delta"):
                records.extend(
                    event_contrast(group, model, event_column, outcome, 2000)
                )
    result = pd.DataFrame(records)
    result.to_csv(
        guard_write(args.out_dir / f"event_aligned_analysis_{args.output_id}.csv"),
        index=False,
    )
    # Parent-cluster confidence intervals for the pooled event contrast,
    # conditional on model step and endpoint success.
    summary = []
    for model, group in event.groupby("model", sort=True):
        for event_column in (
            "first_contact_event",
            "release_event",
            "recontact_event",
            "any_named_event",
        ):
            event_rows = group[group[event_column]]
            control_rows = group[~group[event_column]]
            if event_rows.empty or control_rows.empty:
                continue
            for outcome in ("free_mse", "teacher_one_step_mse", "error_delta"):
                # Matched-stratum parent means: this is descriptive, not a
                # causal event effect.
                event_parent = (
                    event_rows.groupby(["original_demo_id", "model_step"])[outcome]
                    .mean()
                    .groupby(level=0)
                    .mean()
                )
                control_parent = (
                    control_rows.groupby(["original_demo_id", "model_step"])[outcome]
                    .mean()
                    .groupby(level=0)
                    .mean()
                )
                paired = pd.concat(
                    [
                        event_parent.rename("event"),
                        control_parent.rename("control"),
                    ],
                    axis=1,
                ).dropna()
                if paired.empty:
                    continue
                paired["difference"] = paired.event - paired.control
                point, low, high, n_parents = cluster_mean(
                    paired.reset_index(),
                    "difference",
                    "original_demo_id",
                    3000,
                    20261126,
                )
                summary.append(
                    {
                        "model": model,
                        "event": event_column,
                        "outcome": outcome,
                        "n_parents": n_parents,
                        "difference_parent_equal": point,
                        "ci95_low": low,
                        "ci95_high": high,
                    }
                )
    pd.DataFrame(summary).to_csv(
        guard_write(
            args.out_dir / f"event_vs_time_controls_{args.output_id}.csv"
        ),
        index=False,
    )
    write_json_new(
        args.out_dir / f"event_analysis_status_{args.output_id}.json",
        {
            "classification": "EXPLORATORY_EVENT_ASSOCIATION",
            "rows": int(len(event)),
            "note": (
                "No action-amplitude or contact-force matching is available "
                "in the cached timing table; results are not causal."
            ),
            "models": sorted(event.model.unique().tolist()),
        },
    )
    print(json.dumps({"rows": len(event), "summary_rows": len(summary)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
