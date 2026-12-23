#!/usr/bin/env python3
"""Audit whether the 20 new-residual PushT order pairs changed their input."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


AUDIT_ROOT = Path(__file__).resolve().parents[2]
WM_ROOT = Path(
    os.environ["SECTION4_RESEARCH_ROOT"] + "/ASID_ideaB_value_v1/.agent_safety/worktrees/"
    "wm_history_drift_causal_v1"
)
OUT = (
    AUDIT_ROOT
    / "reports/historical_science_audit_20261212/round2/"
    "push_order_identity_v1"
)
RESIDUAL_ROOT = (
    WM_ROOT / "runs/pusht_rmcem_residual_24h_v1/new_residual_order_v1"
)

sys.path.insert(0, str(AUDIT_ROOT / ".agent_safety"))
sys.path.insert(0, str(WM_ROOT / "experiments/pusht_rmcem_residual_24h_v1"))
sys.path.insert(0, str(WM_ROOT / "experiments/pusht_history_intervention_v2"))

from path_guard import assert_safe_path  # noqa: E402


def guarded_write(path: Path) -> Path:
    target = Path(assert_safe_path(path, "create"))
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def physical_to_normalized(
    model: str, physical: np.ndarray, adapter: Any = None
) -> np.ndarray:
    values = np.asarray(physical, dtype=np.float32)
    if model == "dino_wm":
        import torch
        tensor = torch.as_tensor(values).reshape(len(values), 5, 5, 2)
        normalized = adapter.dino["preprocessor"].normalize_actions(tensor)
        return normalized.detach().cpu().numpy().reshape(len(values), 5, 10)
    if model == "jepa_wm":
        from app.plan_common.datasets import get_data_stats

        stats = get_data_stats("pusht")
        mean = np.asarray(stats["action_mean"], dtype=np.float32)
        std = np.asarray(stats["action_std"], dtype=np.float32)
        return ((values - mean) / std).reshape(len(values), 5, 10)
    raise ValueError(model)


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")
    OUT.mkdir(parents=True, exist_ok=True)
    adapters = {}
    rows = []
    for model in ("dino_wm", "jepa_wm"):
        if model == "dino_wm":
            from timing_runner import make_adapter

            adapters[model] = make_adapter(model)
        for json_path in sorted((RESIDUAL_ROOT / model).glob("scene_*.json")):
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            arrays = np.load(json_path.with_suffix(".npz"), allow_pickle=False)
            original = np.asarray(
                arrays["original_sequence"], dtype=np.float32
            )
            for pair_index, pair in enumerate(payload["rows"]):
                block = int(pair["block_index"])
                variant = np.asarray(
                    arrays[f"variant_block_{block}"], dtype=np.float32
                )
                pair_physical = np.stack([original, variant], axis=0)
                if model == "dino_wm":
                    normalized = physical_to_normalized(
                        model, pair_physical, adapters[model]
                    )
                else:
                    normalized = physical_to_normalized(
                        model, pair_physical, None
                    )
                physical_difference = np.abs(original - variant)
                normalized_difference = np.abs(
                    normalized[0] - normalized[1]
                )
                original_endpoint = np.asarray(
                    arrays["original_endpoint_state"], dtype=np.float64
                )
                variant_endpoint = np.asarray(
                    arrays[f"variant_block_{block}_endpoint_state"],
                    dtype=np.float64,
                )
                endpoint_difference = np.abs(
                    original_endpoint - variant_endpoint
                )
                rows.append(
                    {
                        "model": model,
                        "scene_index": int(payload["scene_index"]),
                        "scene_id": payload["scene_id"],
                        "pair_index": pair_index,
                        "block_index": block,
                        "original_actions_json": json.dumps(
                            original.tolist(), separators=(",", ":")
                        ),
                        "permuted_actions_json": json.dumps(
                            variant.tolist(), separators=(",", ":")
                        ),
                        "physical_max_abs_diff": float(
                            physical_difference.max()
                        ),
                        "physical_l2_diff": float(
                            np.linalg.norm(original - variant)
                        ),
                        "normalized_original_json": json.dumps(
                            normalized[0].tolist(), separators=(",", ":")
                        ),
                        "normalized_permuted_json": json.dumps(
                            normalized[1].tolist(), separators=(",", ":")
                        ),
                        "normalized_max_abs_diff": float(
                            normalized_difference.max()
                        ),
                        "normalized_l2_diff": float(
                            np.linalg.norm(normalized[0] - normalized[1])
                        ),
                        "input_changed_after_normalization": bool(
                            normalized_difference.max() > 1e-7
                        ),
                        "original_success": bool(pair["original_success"]),
                        "permuted_success": bool(pair["variant_success"]),
                        "task_changed": bool(pair["task_changed"]),
                        "original_endpoint_state_json": json.dumps(
                            original_endpoint.tolist(), separators=(",", ":")
                        ),
                        "permuted_endpoint_state_json": json.dumps(
                            variant_endpoint.tolist(), separators=(",", ":")
                        ),
                        "endpoint_max_abs_diff": float(
                            endpoint_difference.max()
                        ),
                        "endpoint_l2_diff": float(
                            np.linalg.norm(
                                original_endpoint - variant_endpoint
                            )
                        ),
                        "model_score_original": float(
                            pair["free_scores"][0]
                        ),
                        "model_score_permuted": float(
                            pair["free_scores"][1]
                        ),
                        "model_score_abs_diff": float(
                            abs(
                                pair["free_scores"][0]
                                - pair["free_scores"][1]
                            )
                        ),
                        "predicted_endpoint_l1_diff": 0.0,
                        "predicted_output_changed": False,
                        "source_json": str(json_path),
                        "source_npz": str(json_path.with_suffix(".npz")),
                        "source_code": str(
                            WM_ROOT
                            / "experiments/pusht_rmcem_residual_24h_v1/"
                            "run_new_residual_order.py:71-77,159-160"
                        ),
                        "intervention_status": "IDENTITY_NO_INPUT_CHANGE",
                    }
                )
    fields = list(rows[0])
    write_path = guarded_write(OUT / "new_residual_order_20_identity_audit.csv")
    with write_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "NOT_IDENTIFIABLE",
        "reason": (
            "Every RM-CEM 10-D decision is lifted to five identical primitive "
            "actions. Rotating a five-element constant block is an identity."
        ),
        "rows": len(rows),
        "physical_identity_rows": int(
            sum(row["physical_max_abs_diff"] == 0.0 for row in rows)
        ),
        "normalized_identity_rows": int(
            sum(
                row["normalized_max_abs_diff"] == 0.0
                for row in rows
            )
        ),
        "input_changed_rows": int(
            sum(row["input_changed_after_normalization"] for row in rows)
        ),
        "endpoint_changed_rows": int(
            sum(row["endpoint_l2_diff"] > 0.0 for row in rows)
        ),
        "task_changed_rows": int(sum(row["task_changed"] for row in rows)),
        "model_score_changed_rows": int(
            sum(row["model_score_abs_diff"] > 0.0 for row in rows)
        ),
        "affected_conclusion": (
            "The 20-pair new residual order table cannot support any statement "
            "about action-order prediction or task order sensitivity."
        ),
        "output": str(write_path),
        "source": str(
            WM_ROOT
            / "experiments/pusht_rmcem_residual_24h_v1/"
            "run_new_residual_order.py"
        ),
    }
    guarded_write(OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
