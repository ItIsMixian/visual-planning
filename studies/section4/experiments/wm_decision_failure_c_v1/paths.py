"""Guarded paths and immutable external assets for C-line research."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path


WORKTREE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(
    os.environ["SECTION4_RESEARCH_ROOT"] + "/ASID_ideaB_value_v1"
)
OGBENCH_ROOT = (
    PROJECT_ROOT
    / ".agent_safety/worktrees/ogbench_longhorizon_composition_v1"
)
OGBENCH_EXPERIMENT = (
    OGBENCH_ROOT
    / "experiments/ogbench_longhorizon_decision_value_v1"
)
OGBENCH_SCRIPTS = OGBENCH_EXPERIMENT / "scripts"
OGBENCH_VENDOR = OGBENCH_ROOT / "vendor/ogbench_6eda274"
SAGE_ROOT = (
    OGBENCH_ROOT
    / "vendor/sage_43c0a655bd2bbd33d8047c7588360e193671e9f0"
)
DATASET = (
    PROJECT_ROOT
    / ".agent_safety/cache/ogbench_longhorizon_decision_value_v1/"
    "datasets/cube-double-play-v0.npz"
)
STATE_POLICY = (
    OGBENCH_EXPERIMENT
    / "runs/round1_state_v2/cube-double-play-v0__gciql__seed0/"
    "official_output/OGBench/cube-double-play-v0__gciql__seed0/"
    "sd000_20261208_184353/params_1000000.pkl"
)
LEWM_POLICY = (
    OGBENCH_EXPERIMENT
    / "runs/ogbench_cube_double_component_comparison_v1/assets/lewm.pt"
)
DINOV2_WEIGHTS = Path(
    os.environ["SECTION4_DINOV2_WEIGHTS"]
)

EXPERIMENT_ROOT = WORKTREE_ROOT / "experiments/wm_decision_failure_c_v1"
REPORT_ROOT = WORKTREE_ROOT / "reports/wm_decision_failure_c_v1"
RUN_ROOT = WORKTREE_ROOT / "runs/wm_decision_failure_c_v1"
LOG_ROOT = WORKTREE_ROOT / "logs/wm_decision_failure_c_v1"
CHECKPOINT_INDEX = RUN_ROOT / "checkpoint_manifest_v1.json"
PROTOCOL_ROOT = WORKTREE_ROOT / "protocol"

GUARD_ROOT = WORKTREE_ROOT / ".agent_safety"
if str(GUARD_ROOT) not in sys.path:
    sys.path.insert(0, str(GUARD_ROOT))
from path_guard import assert_safe_path  # noqa: E402


def ensure_dir(path: Path) -> Path:
    target = Path(path)
    if target.exists():
        assert_safe_path(target, "stat")
        return target
    assert_safe_path(target, "mkdir")
    target.mkdir(parents=True, exist_ok=False)
    return target


def guarded_write(path: Path, mode: str = "create") -> Path:
    target = Path(assert_safe_path(path, mode))
    ensure_dir(target.parent)
    return target


def write_json(path: Path, payload: object) -> Path:
    target = guarded_write(path, "write")
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def append_jsonl(path: Path, payload: object) -> None:
    target = guarded_write(path, "append")
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_layout() -> None:
    for path in (
        EXPERIMENT_ROOT,
        REPORT_ROOT,
        RUN_ROOT,
        LOG_ROOT,
    ):
        ensure_dir(path)
