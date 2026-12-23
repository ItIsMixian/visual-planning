#!/usr/bin/env python3
"""Freeze development-selected code, readout and gates before confirmation."""

from __future__ import annotations

import json
from pathlib import Path

from paths import (
    EXPERIMENT_ROOT,
    PROTOCOL_ROOT,
    RUN_ROOT,
    WORKTREE_ROOT,
    write_json,
    sha256,
)


def main() -> int:
    dev_root = RUN_ROOT / "candidate_scores_v1/development"
    readout = dev_root / "readout_v1.npz"
    scripts = [
        EXPERIMENT_ROOT / "generate_candidate_pools.py",
        EXPERIMENT_ROOT / "replay_candidate_pools.py",
        EXPERIMENT_ROOT / "score_candidate_pools.py",
        EXPERIMENT_ROOT / "controlled_latent_interventions.py",
        EXPERIMENT_ROOT / "run_confirmation_integrated.py",
        EXPERIMENT_ROOT / "run_confirmation_integrated_sharded.sh",
        EXPERIMENT_ROOT / "select_scored_confirmation.py",
    ]
    payload = {
        "status": "FROZEN_BEFORE_CONFIRMATION_OUTCOMES",
        "protocol": str(
            PROTOCOL_ROOT / "cube_double_decision_failure_c_v1.md"
        ),
        "protocol_sha256": sha256(
            PROTOCOL_ROOT / "cube_double_decision_failure_c_v1.md"
        ),
        "scripts": [
            {"path": str(path), "sha256": sha256(path)} for path in scripts
        ],
        "start_bank_sha256": sha256(
            RUN_ROOT / "start_bank_v1/start_bank.json"
        ),
        "parent_manifest_sha256": sha256(
            RUN_ROOT / "parents_v2/parent_manifest_v2.json"
        ),
        "confirmation_parent_manifest": str(
            RUN_ROOT
            / "parents_v8/parent_manifest_v8_scored_confirmation.json"
        ),
        "confirmation_parent_manifest_sha256": sha256(
            RUN_ROOT
            / "parents_v8/parent_manifest_v8_scored_confirmation.json"
        ),
        "development_summary_sha256": sha256(
            dev_root / "summary.json"
        ),
        "readout": str(readout),
        "readout_sha256": sha256(readout),
        "frozen_gates": {
            "gate_a_development_min": 32,
            "gate_a_confirmation_min": 16,
            "gate_b_min_e1_to_task_geometry_gap": 0.10,
            "gate_c_min_predicted_readout_gain_over_e1": 0.10,
            "gate_c_cluster_ci_must_exclude_zero": True,
            "confirmation_no_tuning": True,
        },
        "development_results_snapshot": json.loads(
            (dev_root / "summary.json").read_text(encoding="utf-8")
        )["paired_comparisons"],
        "worktree": str(WORKTREE_ROOT),
        "engineering_amendment": (
            "The first confirmation execution is retained as an engineering "
            "pilot only: its candidate-generation image and later scoring image "
            "could come from different process states. The final confirmation "
            "pipeline generates and stores the model current image, current "
            "physical state, candidate actions and true outcomes in one process "
            "per parent. The 20 successful-prefix parents from the pilot are "
            "reused only as a fixed scene list; all old candidate pools and "
            "outcomes are ignored. No scoring readout, model or gate changed."
        ),
    }
    output = RUN_ROOT / "confirm_freeze_v8.json"
    write_json(output, payload)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
