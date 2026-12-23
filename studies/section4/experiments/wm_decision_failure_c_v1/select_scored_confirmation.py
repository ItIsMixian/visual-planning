#!/usr/bin/env python3
"""Select confirmation parents with independently replayed expert success."""

from __future__ import annotations

import json
from pathlib import Path

from paths import RUN_ROOT, ensure_dir, write_json


def main() -> int:
    source_path = (
        RUN_ROOT / "parents_v7/parent_manifest_v7_confirm_remaining.json"
    )
    source = json.loads(source_path.read_text(encoding="utf-8"))
    receipt_root = RUN_ROOT / "candidate_replay_v2/confirmation"
    parents = []
    records = []
    excluded = []
    for parent in source["parents"]:
        if parent["split"] != "confirmation":
            parents.append(parent)
            continue
        path = receipt_root / f"{parent['parent_key']}.json"
        if not path.exists():
            excluded.append(
                {
                    "parent_key": parent["parent_key"],
                    "reason": "NO_INTEGRATED_RECEIPT",
                }
            )
            continue
        receipt = json.loads(path.read_text(encoding="utf-8"))
        records.append(receipt)
        if receipt["expert_success"]:
            parents.append(parent)
        else:
            excluded.append(
                {
                    "parent_key": parent["parent_key"],
                    "reason": "EXPERT_SUFFIX_NOT_REPLAYABLE",
                }
            )
    valid_receipts = [row for row in records if row["expert_success"]]
    if len(valid_receipts) < 16:
        raise RuntimeError(
            f"Only {len(valid_receipts)} valid confirmation parents"
        )
    root = ensure_dir(RUN_ROOT / "parents_v8")
    output = root / "parent_manifest_v8_scored_confirmation.json"
    write_json(
        output,
        {
            **source,
            "status": "FROZEN_SCORED_CONFIRMATION_SET",
            "derived_from": str(source_path),
            "confirmation_valid": len(valid_receipts),
            "excluded": excluded,
            "parents": parents,
        },
    )
    summary = {
        "status": "completed",
        "manifest": str(output),
        "confirmation_valid": len(valid_receipts),
        "confirmation_attempted_remaining": 31,
        "confirmation_integrated_receipts": len(records),
        "confirmation_excluded": excluded,
        "candidates": sum(row["candidates"] for row in valid_receipts),
        "ever_success_candidates": sum(
            row["ever_success_candidates"] for row in valid_receipts
        ),
        "fixed25_success_candidates": sum(
            row["fixed25_success_candidates"] for row in valid_receipts
        ),
        "max_cross_process_prefix_state_error": max(
            row["cross_process_prefix_state_max_error"]
            for row in valid_receipts
        ),
        "results": valid_receipts,
    }
    write_json(receipt_root / "summary.json", summary)
    write_json(root / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
