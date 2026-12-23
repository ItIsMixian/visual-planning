"""Analyze paired N1/NM/F1/FM full and first-segment outcomes."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest


GROUPS = ("N1", "NM", "F1", "FM")
BOOTSTRAP_SEED = 20261206
BOOTSTRAP_DRAWS = 20000


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap_ci(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(
        0, len(values), size=(BOOTSTRAP_DRAWS, len(values))
    )
    estimates = values[draws].mean(axis=1)
    return [
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    ]


def mcnemar_exact(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    left_only = int(np.sum(left & ~right))
    right_only = int(np.sum(right & ~left))
    discordant = left_only + right_only
    pvalue = (
        float(
            binomtest(
                min(left_only, right_only),
                discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
        if discordant
        else 1.0
    )
    return {
        "left_only": left_only,
        "right_only": right_only,
        "discordant": discordant,
        "exact_p": pvalue,
    }


def effect(
    left: np.ndarray,
    right: np.ndarray,
    left_name: str,
    right_name: str,
) -> dict[str, Any]:
    difference = left.astype(np.int8) - right.astype(np.int8)
    return {
        f"{left_name}_minus_{right_name}": float(difference.mean()),
        "paired_bootstrap_95ci": bootstrap_ci(difference),
        "mcnemar": mcnemar_exact(left, right),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=("native_lewm", "dino_wm", "jepa_wm"),
        required=True,
    )
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--score-root", type=Path, required=True)
    parser.add_argument("--execution-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=100)
    parser.add_argument("--indices")
    args = parser.parse_args()
    scenes = json.loads(
        args.scene_manifest.read_text(encoding="utf-8")
    )["scenes"]
    rows = []
    indices = (
        [
            int(value)
            for value in args.indices.split(",")
            if value.strip()
        ]
        if args.indices
        else list(range(args.start, min(args.end, len(scenes))))
    )
    for index in indices:
        execution = read(
            args.execution_root / f"scene_{index:03d}.json"
        )
        score = read(args.score_root / f"scene_{index:03d}.json")
        row = {
            "scene_index": index,
            "scene_id": scenes[index]["scene_id"],
            "N1_F1_same_candidate": not score[
                "selection_changes"
            ]["top1_changed"],
        }
        for group in GROUPS:
            row[f"{group}_success"] = bool(
                execution["groups"][group]["full_success"]
            )
            row[f"{group}_first_segment_success"] = bool(
                execution["groups"][group]["first_segment_success"]
            )
        rows.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_scene.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    full = {
        group: np.asarray(
            [row[f"{group}_success"] for row in rows], dtype=bool
        )
        for group in GROUPS
    }
    first = {
        group: np.asarray(
            [row[f"{group}_first_segment_success"] for row in rows],
            dtype=bool,
        )
        for group in GROUPS
    }
    effects = {
        "F1_minus_N1": effect(full["F1"], full["N1"], "F1", "N1"),
        "N1_minus_NM": effect(full["N1"], full["NM"], "N1", "NM"),
        "FM_minus_NM": effect(full["FM"], full["NM"], "FM", "NM"),
    }
    change_f1_n1 = (
        full["F1"].astype(np.int8) - full["N1"].astype(np.int8)
    )
    change_fm_nm = (
        full["FM"].astype(np.int8) - full["NM"].astype(np.int8)
    )
    interaction = change_fm_nm - change_f1_n1
    effects["interaction"] = {
        "estimate": float(interaction.mean()),
        "paired_bootstrap_95ci": bootstrap_ci(interaction),
        "definition": "(FM-NM) - (F1-N1)",
    }
    n1_f1_changed = ~np.asarray(
        [row["N1_F1_same_candidate"] for row in rows], dtype=bool
    )
    summary = {
        "model": args.model,
        "scenes": len(rows),
        "success_counts": {
            group: int(full[group].sum()) for group in GROUPS
        },
        "success_rates": {
            group: float(full[group].mean()) for group in GROUPS
        },
        "first_segment_success_counts": {
            group: int(first[group].sum()) for group in GROUPS
        },
        "effects": effects,
        "F1_vs_N1_transition": {
            "same_candidate": int(
                sum(row["N1_F1_same_candidate"] for row in rows)
            ),
            "changed_candidate": int(n1_f1_changed.sum()),
            "changed_and_both_success": int(
                np.sum(n1_f1_changed & full["N1"] & full["F1"])
            ),
            "changed_and_both_fail": int(
                np.sum(n1_f1_changed & ~full["N1"] & ~full["F1"])
            ),
            "changed_fix": int(
                np.sum(n1_f1_changed & ~full["N1"] & full["F1"])
            ),
            "changed_break": int(
                np.sum(n1_f1_changed & full["N1"] & ~full["F1"])
            ),
        },
        "outcome_pair_counts": {
            f"{left}_{right}": int(
                np.sum(full[left] & full[right])
            )
            for left, right in (
                ("N1", "NM"),
                ("F1", "FM"),
                ("N1", "F1"),
                ("NM", "FM"),
            )
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
