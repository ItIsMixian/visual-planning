"""Aggregate the common-nine independent confirmation summaries."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/pusht_top1_mean_disentangle_v1"
MODELS = ("native_lewm", "dino_wm", "jepa_wm")


def holm(values: dict[str, float]) -> dict[str, dict[str, float]]:
    ordered = sorted(values.items(), key=lambda item: item[1])
    result = {}
    running = 0.0
    for rank, (model, pvalue) in enumerate(ordered):
        adjusted = min(1.0, (len(ordered) - rank) * pvalue)
        running = max(running, adjusted)
        result[model] = {
            "raw_p": pvalue,
            "holm_adjusted_p": running,
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="common20")
    args = parser.parse_args()
    summaries = {
        model: json.loads(
            (
                REPORT
                / f"confirmation_{args.suffix}_{model}"
                / "summary.json"
            ).read_text(encoding="utf-8")
        )
        for model in MODELS
    }
    corrected = holm(
        {
            model: summaries[model]["effects"]["F1_minus_N1"][
                "mcnemar"
            ]["exact_p"]
            for model in MODELS
        }
    )
    effects = {}
    rng = np.random.default_rng(20261207)
    for left, right in combinations(MODELS, 2):
        import csv

        def read_effect(model):
            rows = list(
                csv.DictReader(
                    (
                        REPORT
                        / f"confirmation_{args.suffix}_{model}"
                        / "per_scene.csv"
                    ).open(encoding="utf-8")
                )
            )
            return np.asarray(
                [
                    int(row["F1_success"] == "True")
                    - int(row["N1_success"] == "True")
                    for row in rows
                ],
                dtype=np.float64,
            )

        difference = read_effect(left) - read_effect(right)
        draws = rng.integers(
            0,
            len(difference),
            size=(20000, len(difference)),
        )
        boot = difference[draws].mean(axis=1)
        effects[f"{left}-{right}"] = {
            "difference": float(difference.mean()),
            "paired_bootstrap_95ci": [
                float(np.quantile(boot, 0.025)),
                float(np.quantile(boot, 0.975)),
            ],
        }
    payload = {
        "classification": "COMMON_INDEPENDENT_CONFIRMATION",
        "completed_scenes_per_model": 20,
        "planned_scenes_per_model": 40,
        "status": "PARTIAL_DUE_TO_RESOURCE_LIMIT",
        "models": summaries,
        "primary_multiplicity": corrected,
        "between_model_F1_minus_N1_differences": effects,
    }
    (REPORT / f"confirmation_aggregate_{args.suffix}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
