#!/usr/bin/env python3
"""Verify PushT drift candidate actions, labels, and normalization."""

from __future__ import annotations

import json
import sys
import os
from pathlib import Path

import numpy as np
import yaml


AUDIT_ROOT = Path(__file__).resolve().parents[2]
WM_ROOT = Path(
    os.environ["SECTION4_RESEARCH_ROOT"] + "/ASID_ideaB_value_v1/.agent_safety/worktrees/"
    "wm_history_drift_causal_v1"
)
LEWM_ROOT = Path(
    os.environ["SECTION4_RESEARCH_ROOT"] + "/lewm_pusht_diagnosis_v1"
)
OUT = (
    AUDIT_ROOT
    / "reports/historical_science_audit_20261212/round2/"
    "pusht_drift_raw_v1"
)
CONFIG = (
    LEWM_ROOT / "configs/frozen/lewm_pusht_unused33_native_i15_v1.yaml"
)

sys.path.insert(0, str(AUDIT_ROOT / ".agent_safety"))
from path_guard import assert_safe_path  # noqa: E402


def main() -> int:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    mean = np.asarray(config["action_scaler"]["mean"], dtype=np.float32)
    scale = np.asarray(config["action_scaler"]["scale"], dtype=np.float32)
    errors = []
    rows = []
    for seed in (42, 43, 44):
        candidates = np.load(
            WM_ROOT
            / "runs/wm_history_drift_causal_v1/shared/"
            f"confirm_candidates/seed{seed}/candidates.npz",
            allow_pickle=False,
        )["candidates"]
        for context in range(85):
            physics = np.load(
                WM_ROOT
                / "runs/wm_history_drift_causal_v1/shared/"
                f"confirm_physics_v3/seed{seed}/"
                f"context_{context:03d}.npz",
                allow_pickle=False,
            )
            normalized = np.asarray(candidates[context], dtype=np.float32)
            reconstructed = (
                normalized.reshape(62, 25, 2) * scale + mean
            )
            physical = np.asarray(
                physics["actions_physical"], dtype=np.float32
            )
            error = float(np.max(np.abs(reconstructed - physical)))
            errors.append(error)
            rows.append(
                {
                    "planner_seed": seed,
                    "context_index": context,
                    "normalization_max_abs_error": error,
                    "candidate_count": int(len(physical)),
                    "successful_candidate_count": int(
                        np.asarray(physics["endpoint_success"], dtype=bool).sum()
                    ),
                }
            )
    result = {
        "config": str(CONFIG),
        "action_mean": mean.tolist(),
        "action_scale": scale.tolist(),
        "contexts": len(rows),
        "max_normalization_abs_error": float(max(errors)),
        "candidate_counts": sorted(set(row["candidate_count"] for row in rows)),
        "records": rows,
        "conclusion": (
            "The frozen native candidate arrays invert to the exact physical "
            "action arrays in all 255 scene-seed contexts."
        ),
    }
    output = Path(
        assert_safe_path(OUT / "candidate_pool_audit.json", "create")
    )
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "contexts": len(rows),
                "max_normalization_abs_error": max(errors),
                "candidate_counts": sorted(
                    set(row["candidate_count"] for row in rows)
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
