"""Aggregate three model analyses and Holm-correct primary F1-N1 p-values."""

from __future__ import annotations

import json
from pathlib import Path
from itertools import combinations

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
    summaries = {
        model: json.loads(
            (REPORT / f"analysis_{model}" / "summary.json").read_text(
                encoding="utf-8"
            )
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
    report_root = REPORT
    effects = {}
    rng = np.random.default_rng(20261206)
    for left, right in combinations(MODELS, 2):
        left_rows = list(
            __import__("csv").DictReader(
                (report_root / f"analysis_{left}" / "per_scene.csv").open(
                    encoding="utf-8"
                )
            )
        )
        right_rows = list(
            __import__("csv").DictReader(
                (report_root / f"analysis_{right}" / "per_scene.csv").open(
                    encoding="utf-8"
                )
            )
        )
        left_effect = np.asarray(
            [
                int(row["F1_success"] == "True")
                - int(row["N1_success"] == "True")
                for row in left_rows
            ],
            dtype=np.float64,
        )
        right_effect = np.asarray(
            [
                int(row["F1_success"] == "True")
                - int(row["N1_success"] == "True")
                for row in right_rows
            ],
            dtype=np.float64,
        )
        difference = left_effect - right_effect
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
        "models": summaries,
        "primary_multiplicity": corrected,
        "between_model_F1_minus_N1_differences": effects,
    }
    (REPORT / "aggregate_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(corrected, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
