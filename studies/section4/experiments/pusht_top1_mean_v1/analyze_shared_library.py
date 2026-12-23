"""Summarize the reused 300-pair shared physical candidate library."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "reports/pusht_contact_mechanism_v1/exploration"
OUTPUT = ROOT / "reports/pusht_top1_mean_disentangle_v1"
MODELS = ("native_lewm", "dino_wm", "jepa_wm")


def main() -> int:
    rows = list(
        csv.DictReader(
            (SOURCE / "per_pair_exploration.csv").open(encoding="utf-8")
        )
    )
    clear = [row for row in rows if row["real_value_clear"] == "True"]
    table = []
    for model in MODELS:
        wrong = [
            row for row in clear if row[f"{model}_NONE_wrong"] == "True"
        ]
        correct = [
            row for row in clear if row[f"{model}_NONE_wrong"] == "False"
        ]
        fixed = [
            row for row in wrong
            if row[f"{model}_SLOT_4_wrong"] == "False"
        ]
        broken = [
            row for row in correct
            if row[f"{model}_SLOT_4_wrong"] == "True"
        ]
        table.append(
            {
                "model": model,
                "action_pairs": len(rows),
                "decidable_pairs": len(clear),
                "ties": len(rows) - len(clear),
                "original_misranked": len(wrong),
                "fixed": len(fixed),
                "broken": len(broken),
                "net": len(fixed) - len(broken),
                "net_over_all_decidable": (
                    (len(fixed) - len(broken)) / len(clear)
                ),
                "handoff_dependency": (
                    "UNMEASURED for the full shared library; "
                    "true labels currently use the Native common handoff"
                ),
            }
        )
    clear_pairs = json.loads(
        (
            ROOT
            / "runs/pusht_top1_mean_disentangle_v1/"
            "shared_clear_pairs/pairs.json"
        ).read_text(encoding="utf-8")
    )
    source_by_pair = {
        int(row["pair_index"]): row for row in clear
    }
    dino_dir = (
        ROOT
        / "runs/pusht_top1_mean_disentangle_v1/"
        "shared_clear_handoff_dino_v1"
    )
    handoff_rows = []
    for path in sorted(dino_dir.glob("pair_*.json")):
        local_index = int(path.stem.split("_")[1])
        source_index = int(
            clear_pairs["source_pair_indices"][local_index]
        )
        native_label = source_by_pair[source_index]["true_better"]
        dino_label = json.loads(path.read_text(encoding="utf-8"))["better"]
        handoff_rows.append(
            {
                "local_pair_index": local_index,
                "source_pair_index": source_index,
                "native_label": native_label,
                "dino_label": dino_label,
                "label_changed": native_label != dino_label,
            }
        )
    output = OUTPUT / "shared_library_summary.json"
    output.write_text(
        json.dumps(
            {
                "classification": "REUSED_SHARED_ACTION_LIBRARY_DIAGNOSTIC",
                "source": str(SOURCE / "summary.json"),
                "models": table,
                "alternative_handoff_partial": {
                    "policy": "DINO-WM i15",
                    "completed": len(handoff_rows),
                    "planned_clear_pairs": len(clear),
                    "status": "PARTIAL_DUE_TO_RESOURCE_LIMIT",
                    "label_changes": sum(
                        row["label_changed"] for row in handoff_rows
                    ),
                    "rows": handoff_rows,
                },
                "warning": (
                    "Conditional diagnostic; not a fresh population estimate"
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(table, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
