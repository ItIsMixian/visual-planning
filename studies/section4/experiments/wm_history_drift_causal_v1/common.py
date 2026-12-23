"""Shared guarded paths and provenance helpers."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


WORKTREE_ROOT = Path(__file__).resolve().parents[2]
MAIN_ROOT = WORKTREE_ROOT.parents[2]
LEWM_ROOT = MAIN_ROOT.parent / "lewm_pusht_diagnosis_v1"
DINO_ROOT = MAIN_ROOT.parent / "dino_wm_diagnosis_v1"
DINO_CHECKPOINT = (
    DINO_ROOT
    / "checkpoints/outputs/pusht/checkpoints/model_latest.pth"
)
PREVIOUS_MECHANISM = (
    MAIN_ROOT / ".agent_safety/worktrees/wm_mechanism_diagnosis_v1"
)
PREVIOUS_CROSSMODEL = (
    MAIN_ROOT / ".agent_safety/worktrees/wm_crossmodel_localization_v1"
)
REPORT_ROOT = WORKTREE_ROOT / "reports/wm_history_drift_causal_v1"
RUN_ROOT = WORKTREE_ROOT / "runs/wm_history_drift_causal_v1"
PROJECT = WORKTREE_ROOT
H300 = LEWM_ROOT / "configs/scenarios/official_push_300_grouped_v1.json"
H33 = (
    LEWM_ROOT
    / "configs/scenarios/official_push_unused_demos_33_v1.json"
)
H300_EVAL = LEWM_ROOT / "runs/b_cross_round_official300_eval_v1"
H300_CANDIDATES = (
    LEWM_ROOT
    / "runs/b_cross_round_official300_candidates_v1/candidate_libraries"
)
DATASET = LEWM_ROOT / "datasets/hf_pusht/pusht_expert_train.h5"
NATIVE_CHECKPOINT = LEWM_ROOT / "checkpoints/quentinll_lewm-pusht"
NATIVE_POLICY = (
    LEWM_ROOT / "configs/frozen/lewm_pusht_unused33_native_i15_v1.yaml"
)
PREVIOUS_D60 = (
    MAIN_ROOT / "reports/pusht_distribution_crossover_v1/scene_manifest.json"
)
PREVIOUS_NEW100 = (
    MAIN_ROOT
    / ".agent_safety/worktrees/wm_method_screening_v1/"
    "reports/wm_method_screening_v1/new100_scene_manifest.json"
)
PREVIOUS_CROSSMODEL_CONFIRM = (
    PREVIOUS_CROSSMODEL
    / "reports/wm_crossmodel_localization_v1/confirm_manifest.json"
)

GUARD_ROOT = WORKTREE_ROOT / ".agent_safety"
if str(GUARD_ROOT) not in sys.path:
    sys.path.insert(0, str(GUARD_ROOT))
from path_guard import assert_safe_path  # noqa: E402


def guard_read(path: str | Path) -> Path:
    resolved = Path(path).resolve(strict=True)
    if resolved == MAIN_ROOT or MAIN_ROOT in resolved.parents:
        return resolved
    if os.environ.get("ASID_TEMP_SIBLING_READ_SCOPE") != "1":
        raise RuntimeError("sibling read scope is not enabled")
    return assert_safe_path(resolved, "read")


def guard_write(path: str | Path, operation: str = "create") -> Path:
    return assert_safe_path(path, operation)


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    if target.exists():
        return guard_write(target, "stat")
    guard_write(target, "mkdir")
    target.mkdir(parents=True, exist_ok=False)
    return target


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with guard_read(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_new(path: str | Path, payload: object) -> Path:
    target = Path(path)
    if target.exists():
        raise FileExistsError(target)
    ensure_dir(target.parent)
    guard_write(target)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def git_state() -> dict[str, object]:
    def command(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=WORKTREE_ROOT,
            text=True,
            capture_output=True,
            check=True,
        ).stdout

    status = command("status", "--short").strip()
    diff = subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        cwd=WORKTREE_ROOT,
        text=True,
        capture_output=True,
        check=False,
    ).stdout
    return {
        "commit": command("rev-parse", "HEAD").strip(),
        "branch": command("branch", "--show-current").strip(),
        "dirty": bool(status),
        "status_short": status.splitlines() if status else [],
        "tracked_diff_sha256": hashlib.sha256(
            diff.encode("utf-8")
        ).hexdigest(),
    }

