#!/usr/bin/env python3
"""Freeze a new Cube-double start bank without consulting sealed starts."""

from __future__ import annotations

import hashlib
from collections import Counter

from paths import (
    DATASET,
    EXPERIMENT_ROOT,
    LEWM_POLICY,
    PROTOCOL_ROOT,
    RUN_ROOT,
    STATE_POLICY,
    WORKTREE_ROOT,
    ensure_layout,
    sha256,
    write_json,
)


PROTOCOL_VERSION = "C-CUBE-DECISION-FAILURE-V1"
NAMESPACE = "C_CUBE_DOUBLE_START_BANK_20261213"
TOTAL_EPISODES = 300
EPISODES_PER_TASK = 60
TASKS = (1, 2, 3, 4, 5)


def derived_seed(task_id: int, index: int) -> int:
    payload = f"{NAMESPACE}|task={task_id}|index={index}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    # Positive int32 namespace, remote from all historical development seeds.
    return 1_500_000_000 + int.from_bytes(digest[:4], "big") % 400_000_000


def main() -> int:
    ensure_layout()
    episode_id = 0
    rows = []
    for task_id in TASKS:
        for task_index in range(EPISODES_PER_TASK):
            seed = derived_seed(task_id, task_index)
            split_byte = hashlib.sha256(
                f"{NAMESPACE}|split|task={task_id}|index={task_index}|seed={seed}".encode(
                    "utf-8"
                )
            ).digest()[0]
            split = "development" if split_byte < 179 else "confirmation"
            rows.append(
                {
                    "task_id": task_id,
                    "episode_id": episode_id,
                    "task_index": task_index,
                    "reset_seed": seed,
                    "split": split,
                }
            )
            episode_id += 1
    if len({row["reset_seed"] for row in rows}) != TOTAL_EPISODES:
        raise AssertionError("Derived seed collision")
    if len({(row["task_id"], row["episode_id"]) for row in rows}) != TOTAL_EPISODES:
        raise AssertionError("Parent ID collision")
    split_counts = Counter(row["split"] for row in rows)
    payload = {
        "status": "FROZEN_BEFORE_OUTCOMES",
        "protocol_version": PROTOCOL_VERSION,
        "namespace": NAMESPACE,
        "seed_formula": (
            "1_500_000_000 + int.from_bytes("
            "sha256(namespace|task|index)[:4], 'big') % 400_000_000"
        ),
        "sealed_start_policy": (
            "No sealed-start manifest was opened or queried. The same 1.5-1.9B "
            "derived integer namespace is used for all 300 predeclared starts."
        ),
        "split_rule": (
            "sha256(namespace|split|task|index|seed)[0] < 179 => development, "
            "otherwise confirmation"
        ),
        "tasks": list(TASKS),
        "episodes_per_task": EPISODES_PER_TASK,
        "episodes": rows,
        "split_counts_before_outcomes": dict(split_counts),
        "asset_hashes": {
            "lewm_policy": sha256(LEWM_POLICY),
            "state_gciql_policy": sha256(STATE_POLICY),
            "play_dataset": sha256(DATASET),
        },
    }
    out = RUN_ROOT / "start_bank_v1/start_bank.json"
    write_json(out, payload)
    write_json(
        RUN_ROOT / "start_bank_v1/freeze_receipt.json",
        {
            "start_bank": str(out),
            "start_bank_sha256": sha256(out),
            "protocol_directory": str(PROTOCOL_ROOT),
            "worktree_root": str(WORKTREE_ROOT),
            "experiment_root": str(EXPERIMENT_ROOT),
            "episodes": len(rows),
            "split_counts": dict(split_counts),
        },
    )
    print(out)
    print(dict(split_counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
