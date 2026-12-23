"""Build the clear-value subset of the existing shared action library."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / "runs/pusht_contact_mechanism_v1/shared_history"
OUTPUT = ROOT / "runs/pusht_top1_mean_disentangle_v1/shared_clear_pairs"


def main() -> int:
    records = json.loads(
        (SHARED / "pairs.json").read_text(encoding="utf-8")
    )["records"]
    actions = np.load(SHARED / "action_pairs.npz")["actions"]
    clear = {
        int(row["pair_index"])
        for row in csv.DictReader(
            (
                ROOT
                / "reports/pusht_contact_mechanism_v1/"
                "exploration/per_pair_exploration.csv"
            ).open(encoding="utf-8")
        )
        if row["real_value_clear"] == "True"
    }
    selected = sorted(clear)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        OUTPUT / "action_pairs.npz",
        actions=actions[selected],
    )
    (OUTPUT / "pairs.json").write_text(
        json.dumps(
            {
                "classification": "SHARED_LIBRARY_CLEAR_VALUE_SUBSET",
                "pair_count": len(selected),
                "source_pair_indices": selected,
                "records": [records[index] for index in selected],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"pair_count": len(selected)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
