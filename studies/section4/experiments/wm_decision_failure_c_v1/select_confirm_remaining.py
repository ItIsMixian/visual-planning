#!/usr/bin/env python3
"""Exclude the one confirmation parent consumed during execution plumbing."""

from __future__ import annotations

import json

from paths import RUN_ROOT, ensure_dir, write_json


def main() -> int:
    source_path = (
        RUN_ROOT / "parents_v3/parent_manifest_v3_confirm_replayable.json"
    )
    source = json.loads(source_path.read_text(encoding="utf-8"))
    excluded = {"t02_ep089"}
    parents = [row for row in source["parents"] if row["parent_key"] not in excluded]
    payload = {
        **source,
        "status": "FROZEN_BEFORE_REMAINING_CONFIRMATION_OUTCOMES",
        "derived_from": str(source_path),
        "excluded_after_execution_plumbing_only": sorted(excluded),
        "exclusion_reason": (
            "One confirmation parent completed during the serial integrated "
            "runner before sharding. It is excluded so all scored confirmation "
            "parents remain unopened. No scoring code, readout or gate changed."
        ),
        "parents": parents,
    }
    root = ensure_dir(RUN_ROOT / "parents_v7")
    output = root / "parent_manifest_v7_confirm_remaining.json"
    write_json(output, payload)
    write_json(
        root / "summary.json",
        {
            "manifest": str(output),
            "confirmation_parents": sum(
                row["split"] == "confirmation" for row in parents
            ),
            "development_parents": sum(
                row["split"] == "development" for row in parents
            ),
            "excluded": sorted(excluded),
        },
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
