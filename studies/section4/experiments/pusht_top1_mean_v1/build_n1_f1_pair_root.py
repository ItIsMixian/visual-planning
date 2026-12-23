"""Build N1 versus F1 action pairs for support/counterexample figures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/pusht_top1_mean_disentangle_v1"
OUTPUT = ROOT / "runs/pusht_top1_mean_disentangle_v1/n1_f1_figure_pairs"
INDICES = (7, 62)


def main() -> int:
    records = []
    actions = []
    for scene_index in INDICES:
        score = json.loads(
            (
                ROOT
                / "runs/pusht_top1_mean_disentangle_v1/"
                "scoring_native_full_v1"
                / f"scene_{scene_index:03d}.json"
            ).read_text(encoding="utf-8")
        )
        pair = np.stack(
            [
                np.asarray(score["none_top1"]["physical"]),
                np.asarray(score["first_top1"]["physical"]),
            ]
        ).astype(np.float32)
        actions.append(pair)
        records.append(
            {
                "pair_id": f"native_N1_F1_{scene_index:03d}",
                "scene_index": scene_index,
                "scene_id": score["scene_id"],
                "action_sha256": hashlib.sha256(
                    np.ascontiguousarray(pair).tobytes()
                ).hexdigest(),
            }
        )
    OUTPUT.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        OUTPUT / "action_pairs.npz",
        actions=np.asarray(actions, dtype=np.float32),
    )
    (OUTPUT / "pairs.json").write_text(
        json.dumps(
            {
                "classification": "NATIVE_N1_F1_FIGURE_PAIRS",
                "pair_count": len(records),
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
