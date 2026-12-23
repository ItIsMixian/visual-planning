"""Analyze first-25-step A/B ranking across models and prediction times."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


MODELS = ("native_lewm", "dino_wm", "jepa_wm")
DIR_PREFIX = {
    "native_lewm": "native",
    "dino_wm": "dino",
    "jepa_wm": "jepa",
}


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def correct(preference: str, truth: str) -> bool | None:
    if truth == "tie" or preference == "tie":
        return None
    return preference == truth


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument("--timeline-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = read(args.pair_root / "pairs.json")
    rows = []
    k_rows = []
    for pair in pairs["records"]:
        index = int(pair["pair_index"])
        truth = pair["better"]
        for model in MODELS:
            score = read(
                args.timeline_root
                / f"timeline_{DIR_PREFIX[model]}_v1"
                / f"pair_{index:03d}.json"
            )
            free_correct = correct(score["FREE"], truth)
            reset_correct = correct(score["RESET4"], truth)
            true_correct = correct(score["TRUE_END"], truth)
            opposite_times = []
            for k, timeline in score["timeline"].items():
                free_pref = timeline["free_preference"]
                true_pref = timeline["true_preference"]
                disagreement = (
                    free_pref != "tie"
                    and true_pref != "tie"
                    and free_pref != true_pref
                )
                if disagreement:
                    opposite_times.append(int(k[1:]))
                k_rows.append(
                    {
                        "scene_index": index,
                        "scene_id": pair["scene_id"],
                        "outcome": pair["outcome"],
                        "physical_truth": truth,
                        "model": model,
                        "k": int(k[1:]),
                        "physical_step": timeline["physical_step"],
                        "free_advantage_B_minus_A": timeline[
                            "free_b_minus_a_advantage"
                        ],
                        "true_advantage_B_minus_A": timeline[
                            "true_b_minus_a_advantage"
                        ],
                        "relative_bias": timeline["relative_bias"],
                        "A_cost_error": timeline["A_cost_error"],
                        "B_cost_error": timeline["B_cost_error"],
                        "free_preference": free_pref,
                        "true_preference": true_pref,
                        "preference_disagreement": disagreement,
                    }
                )
            rows.append(
                {
                    "scene_index": index,
                    "scene_id": pair["scene_id"],
                    "outcome": pair["outcome"],
                    "physical_truth": truth,
                    "model": model,
                    "A_first_success": pair["A"]["success"],
                    "B_first_success": pair["B"]["success"],
                    "A_success_step": pair["A"]["success_step"],
                    "B_success_step": pair["B"]["success_step"],
                    "A_endpoint_distance": pair["A"]["position_error"],
                    "B_endpoint_distance": pair["B"]["position_error"],
                    "FREE": score["FREE"],
                    "RESET4": score["RESET4"],
                    "TRUE_END": score["TRUE_END"],
                    "FREE_correct": free_correct,
                    "RESET4_correct": reset_correct,
                    "TRUE_END_correct": true_correct,
                    "RESET4_fixed": bool(
                        free_correct is False and reset_correct is True
                    ),
                    "RESET4_broke": bool(
                        free_correct is True and reset_correct is False
                    ),
                    "earliest_opposite_preference_k": (
                        min(opposite_times) if opposite_times else None
                    ),
                    "final_opposite_preference": (
                        score["FREE"]
                        != score["TRUE_END"]
                        and score["FREE"] != "tie"
                        and score["TRUE_END"] != "tie"
                    ),
                    "old_FREE_preference": pair[
                        "old_FREE_preference"
                    ],
                    "old_RESET4_preference": pair[
                        "old_RESET4_preference"
                    ],
                }
            )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_pair_model.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "per_pair_k.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(k_rows[0]))
        writer.writeheader()
        writer.writerows(k_rows)
    summary = {
        "pair_fourfold": pairs["outcome_counts"],
        "A_B_first_segment_success": pairs[
            "first_segment_successes"
        ],
        "same_candidate": pairs["same_candidate"],
        "different_candidate_same_prefix": pairs[
            "different_candidate_same_prefix"
        ],
        "different_prefix_same_outcome": pairs[
            "different_prefix_same_outcome"
        ],
        "models": {},
    }
    for model in MODELS:
        model_rows = [row for row in rows if row["model"] == model]
        clear = [
            row for row in model_rows if row["physical_truth"] != "tie"
        ]
        fix = [row for row in clear if row["outcome"] == "fix"]
        breaks = [row for row in clear if row["outcome"] == "break"]
        by_outcome = {}
        for outcome in ("fix", "break", "both_success", "both_fail"):
            subset = [row for row in clear if row["outcome"] == outcome]
            by_outcome[outcome] = {
                "pairs": len(subset),
                "FREE_correct": sum(
                    row["FREE_correct"] is True for row in subset
                ),
                "RESET4_correct": sum(
                    row["RESET4_correct"] is True for row in subset
                ),
                "TRUE_END_correct": sum(
                    row["TRUE_END_correct"] is True for row in subset
                ),
                "RESET4_fixed": sum(
                    row["RESET4_fixed"] for row in subset
                ),
                "RESET4_broke": sum(
                    row["RESET4_broke"] for row in subset
                ),
            }
        model_k_rows = [
            row for row in k_rows if row["model"] == model
        ]
        free_wrong = [
            row for row in clear if row["FREE_correct"] is False
        ]
        final_bias = Counter()
        for row in free_wrong:
            k5 = next(
                item
                for item in model_k_rows
                if item["scene_index"] == row["scene_index"]
                and item["k"] == 5
            )
            a_error = float(k5["A_cost_error"])
            b_error = float(k5["B_cost_error"])
            if a_error < 0 and b_error > 0:
                final_bias["both_A_overestimated_and_B_underestimated"] += 1
            elif a_error < 0 and abs(a_error) >= abs(b_error):
                final_bias["A_overestimated"] += 1
            elif b_error > 0 and abs(b_error) > abs(a_error):
                final_bias["B_underestimated"] += 1
            else:
                final_bias["other_or_mixed"] += 1
        summary["models"][model] = {
            "clear_pairs": len(clear),
            "FREE_correct": sum(
                row["FREE_correct"] is True for row in clear
            ),
            "RESET4_correct": sum(
                row["RESET4_correct"] is True for row in clear
            ),
            "TRUE_END_correct": sum(
                row["TRUE_END_correct"] is True for row in clear
            ),
            "FREE_wrong_and_TRUE_END_correct": sum(
                row["FREE_correct"] is False
                and row["TRUE_END_correct"] is True
                for row in clear
            ),
            "FREE_wrong_and_TRUE_END_wrong": sum(
                row["FREE_correct"] is False
                and row["TRUE_END_correct"] is False
                for row in clear
            ),
            "FREE_correct_and_TRUE_END_wrong": sum(
                row["FREE_correct"] is True
                and row["TRUE_END_correct"] is False
                for row in clear
            ),
            "RESET4_fixed": sum(
                row["RESET4_fixed"] for row in clear
            ),
            "RESET4_broke": sum(
                row["RESET4_broke"] for row in clear
            ),
            "by_outcome": by_outcome,
            "preference_disagreement_by_k": {
                str(k): sum(
                    row["preference_disagreement"]
                    for row in model_k_rows
                    if row["k"] == k
                )
                for k in range(1, 6)
            },
            "first_opposite_preference_distribution": dict(
                Counter(
                    str(row["earliest_opposite_preference_k"])
                    for row in model_rows
                    if row["earliest_opposite_preference_k"] is not None
                )
            ),
            "first_opposite_preference_distribution_free_wrong": dict(
                Counter(
                    str(row["earliest_opposite_preference_k"])
                    for row in free_wrong
                    if row["earliest_opposite_preference_k"] is not None
                )
            ),
            "final_free_vs_true_opposite": sum(
                row["final_opposite_preference"] for row in model_rows
            ),
            "FREE_wrong_final_bias_source": dict(final_bias),
            "old_selection_replay": {
                "FREE_A_or_tie": sum(
                    row["old_FREE_preference"] in {"A", "tie"}
                    for row in model_rows
                ),
                "RESET4_B_or_tie": sum(
                    row["old_RESET4_preference"] in {"B", "tie"}
                    for row in model_rows
                ),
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
