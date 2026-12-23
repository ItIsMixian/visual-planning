"""Render the main 2x2 and shared-action tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/pusht_top1_mean_disentangle_v1"


def main() -> int:
    aggregate = json.loads(
        (REPORT / "aggregate_summary.json").read_text(encoding="utf-8")
    )
    rows = []
    for model, summary in aggregate["models"].items():
        transition = summary["F1_vs_N1_transition"]
        effects = summary["effects"]
        rows.append(
            {
                "model": model,
                "N1": summary["success_counts"]["N1"],
                "NM": summary["success_counts"]["NM"],
                "F1": summary["success_counts"]["F1"],
                "FM": summary["success_counts"]["FM"],
                "F1_minus_N1_pp": 100
                * effects["F1_minus_N1"]["F1_minus_N1"],
                "F1_minus_N1_ci_low": 100
                * effects["F1_minus_N1"]["paired_bootstrap_95ci"][0],
                "F1_minus_N1_ci_high": 100
                * effects["F1_minus_N1"]["paired_bootstrap_95ci"][1],
                "N1_minus_NM_pp": 100
                * effects["N1_minus_NM"]["N1_minus_NM"],
                "FM_minus_NM_pp": 100
                * effects["FM_minus_NM"]["FM_minus_NM"],
                "interaction_pp": 100
                * effects["interaction"]["estimate"],
                "same_candidate": transition["same_candidate"],
                "changed_both_success": transition[
                    "changed_and_both_success"
                ],
                "changed_both_fail": transition["changed_and_both_fail"],
                "F1_fix": transition["changed_fix"],
                "F1_break": transition["changed_break"],
                "first_N1": summary["first_segment_success_counts"]["N1"],
                "first_NM": summary["first_segment_success_counts"]["NM"],
                "first_F1": summary["first_segment_success_counts"]["F1"],
                "first_FM": summary["first_segment_success_counts"]["FM"],
                "holm_p": aggregate["primary_multiplicity"][model][
                    "holm_adjusted_p"
                ],
            }
        )
    with (REPORT / "main_table.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| Model | N1 | NM | F1 | FM | F1−N1 (95% CI) | Holm p | N1−NM | FM−NM | Interaction | First-25-step success N1/NM/F1/FM | N1→F1 transition |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {model} | {N1} | {NM} | {F1} | {FM} | "
            "{F1_minus_N1_pp:+.1f} pp "
            "[{F1_minus_N1_ci_low:+.1f},{F1_minus_N1_ci_high:+.1f}] | "
            "{holm_p:.5f} | {N1_minus_NM_pp:+.1f} pp | "
            "{FM_minus_NM_pp:+.1f} pp | {interaction_pp:+.1f} pp | "
            "{first_N1}/{first_NM}/{first_F1}/{first_FM} | "
            "same {same_candidate}; same win/loss "
            "{changed_both_success}/{changed_both_fail}; Fix/Break "
            "{F1_fix}/{F1_break} |".format(**row)
        )
    (REPORT / "main_table.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    shared = json.loads(
        (REPORT / "shared_library_summary.json").read_text(
            encoding="utf-8"
        )
    )
    shared_lines = [
        "| Model | Original wrong / decidable | Fixed | Broken | Net | Net rate | Ties/all |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in shared["models"]:
        shared_lines.append(
            f"| {row['model']} | {row['original_misranked']}/"
            f"{row['decidable_pairs']} | {row['fixed']} | {row['broken']} | "
            f"{row['net']:+d} | {100*row['net_over_all_decidable']:+.1f} pp | "
            f"{row['ties']}/{row['action_pairs']} |"
        )
    (REPORT / "shared_action_table.md").write_text(
        "\n".join(shared_lines) + "\n", encoding="utf-8"
    )
    print(json.dumps({"main_rows": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
