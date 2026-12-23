"""Render main, shared-library, and confirmation tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/pusht_top1_mean_disentangle_v1"
MODELS = ("native_lewm", "dino_wm", "jepa_wm")
LABELS = {
    "native_lewm": "Native LeWM",
    "dino_wm": "DINO-WM",
    "jepa_wm": "JEPA-WM",
}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    aggregate = read(REPORT / "aggregate_summary.json")
    main_rows = []
    for model in MODELS:
        summary = aggregate["models"][model]
        transition = summary["F1_vs_N1_transition"]
        effects = summary["effects"]
        main_rows.append(
            {
                "model": model,
                "N1": summary["success_counts"]["N1"],
                "NM": summary["success_counts"]["NM"],
                "F1": summary["success_counts"]["F1"],
                "FM": summary["success_counts"]["FM"],
                "F1_minus_N1_pp": 100 * effects["F1_minus_N1"][
                    "F1_minus_N1"
                ],
                "F1_minus_N1_ci_low": 100 * effects["F1_minus_N1"][
                    "paired_bootstrap_95ci"
                ][0],
                "F1_minus_N1_ci_high": 100 * effects["F1_minus_N1"][
                    "paired_bootstrap_95ci"
                ][1],
                "F1_minus_N1_holm_p": aggregate["primary_multiplicity"][
                    model
                ]["holm_adjusted_p"],
                "N1_minus_NM_pp": 100 * effects["N1_minus_NM"][
                    "N1_minus_NM"
                ],
                "FM_minus_NM_pp": 100 * effects["FM_minus_NM"][
                    "FM_minus_NM"
                ],
                "interaction_pp": 100 * effects["interaction"]["estimate"],
                "interaction_ci_low": 100 * effects["interaction"][
                    "paired_bootstrap_95ci"
                ][0],
                "interaction_ci_high": 100 * effects["interaction"][
                    "paired_bootstrap_95ci"
                ][1],
                "same_candidate": transition["same_candidate"],
                "changed_both_success": transition[
                    "changed_and_both_success"
                ],
                "changed_both_fail": transition["changed_and_both_fail"],
                "F1_Fix": transition["changed_fix"],
                "F1_Break": transition["changed_break"],
            }
        )
    with (REPORT / "main_table.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(main_rows[0]))
        writer.writeheader()
        writer.writerows(main_rows)
    main_md = [
        "| Model | N1 | NM | F1 | FM | F1−N1 | 95% CI | Holm p | N1−NM | FM−NM | Interaction | Same candidate | Changed same success/fail | F1 Fix/Break |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in main_rows:
        main_md.append(
            "| {model} | {N1} | {NM} | {F1} | {FM} | "
            "{F1_minus_N1_pp:+.1f} pp | [{F1_minus_N1_ci_low:+.1f},"
            "{F1_minus_N1_ci_high:+.1f}] | {F1_minus_N1_holm_p:.5f} | "
            "{N1_minus_NM_pp:+.1f} pp | {FM_minus_NM_pp:+.1f} pp | "
            "{interaction_pp:+.1f} pp [{interaction_ci_low:+.1f},"
            "{interaction_ci_high:+.1f}] | {same_candidate} | "
            "{changed_both_success}/{changed_both_fail} | {F1_Fix}/{F1_Break} |".format(
                **row
            )
        )
    (REPORT / "main_table.md").write_text(
        "\n".join(main_md) + "\n", encoding="utf-8"
    )

    shared = read(REPORT / "shared_library_summary.json")["models"]
    shared_md = [
        "| Model | Original wrong / decidable | Fixed | Broken | Net | Net rate | Ties / all pairs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in shared:
        shared_md.append(
            f"| {LABELS[row['model']]} | {row['original_misranked']}/"
            f"{row['decidable_pairs']} | {row['fixed']} | {row['broken']} | "
            f"{row['net']:+d} | {100*row['net_over_all_decidable']:+.1f} pp | "
            f"{row['ties']}/{row['action_pairs']} |"
        )
    (REPORT / "shared_action_table.md").write_text(
        "\n".join(shared_md) + "\n", encoding="utf-8"
    )

    confirmation = read(REPORT / "confirmation_aggregate_common20.json")
    confirm_md = [
        "| Model | N1 | NM | F1 | FM | F1−N1 95% CI | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        summary = confirmation["models"][model]
        effect = summary["effects"]["F1_minus_N1"]
        confirm_md.append(
            f"| {LABELS[model]} | {summary['success_counts']['N1']}/20 | "
            f"{summary['success_counts']['NM']}/20 | "
            f"{summary['success_counts']['F1']}/20 | "
            f"{summary['success_counts']['FM']}/20 | "
            f"{100*effect['F1_minus_N1']:+.1f} pp "
            f"[{100*effect['paired_bootstrap_95ci'][0]:+.1f},"
            f"{100*effect['paired_bootstrap_95ci'][1]:+.1f}] | "
            f"{confirmation['primary_multiplicity'][model]['holm_adjusted_p']:.4f} |"
        )
    (REPORT / "confirmation_common20_table.md").write_text(
        "\n".join(confirm_md) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "main_rows": len(main_rows),
                "shared_models": len(shared),
                "confirmation_models": len(MODELS),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
