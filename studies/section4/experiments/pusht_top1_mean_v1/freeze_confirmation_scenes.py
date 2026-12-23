"""Freeze fresh starts for top-1 versus elite-mean confirmation."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

THIS = Path(__file__).resolve()
HISTORY_EXP = THIS.parents[1] / "pusht_history_intervention_v2"
sys.path.insert(0, str(HISTORY_EXP))
sys.path.insert(0, str(THIS.parents[1] / "wm_history_drift_causal_v1"))

from common import (  # noqa: E402
    DATASET,
    H300,
    H33,
    PREVIOUS_CROSSMODEL_CONFIRM,
    PREVIOUS_D60,
    PREVIOUS_NEW100,
)
from freeze_scenes import path_result, scenes  # noqa: E402


SEED = 20261207
TARGET = 40
ROOT = THIS.parents[2]
OUTPUT = (
    ROOT
    / "reports/pusht_top1_mean_disentangle_v1/"
    "confirmation_scene_manifest_v1.json"
)


def main() -> int:
    prior_paths = [
        H300,
        H33,
        PREVIOUS_D60,
        PREVIOUS_NEW100,
        PREVIOUS_CROSSMODEL_CONFIRM,
        ROOT / "reports/wm_history_drift_causal_v1/confirm_manifest.json",
        ROOT
        / "reports/pusht_history_intervention_v2/scene_manifest_v1.json",
        ROOT
        / "reports/pusht_timing_intervention_v1/scene_manifest_test_v1.json",
        ROOT
        / "reports/pusht_contact_mechanism_v1/confirmation/scene_manifest_v3.json",
        ROOT
        / "reports/pusht_causal_mechanism_v1/confirmation_scene_manifest_v1.json",
    ]
    prior_pairs = set()
    prior_fingerprints = set()
    for path in prior_paths:
        if not path.exists():
            continue
        for scene in scenes(path):
            episode = int(scene["official_trajectory_id"])
            start = int(
                scene.get("start_step", scene.get("start_index", -1))
            )
            if start >= 0:
                prior_pairs.add((episode, start))
            prior_fingerprints.add(
                hashlib.sha256(
                    np.asarray(
                        scene["initial_state"], dtype=np.float64
                    ).round(8).tobytes()
                ).hexdigest()
            )
    rng = np.random.default_rng(SEED)
    demos = list(range(185))
    rng.shuffle(demos)
    accepted = []
    with h5py.File(DATASET, "r") as handle:
        lengths = np.asarray(handle["ep_len"][:], dtype=np.int64)
        offsets = np.asarray(handle["ep_offset"][:], dtype=np.int64)
        for demo in demos:
            episodes = [
                episode
                for episode in range(
                    demo * 101,
                    min((demo + 1) * 101, len(lengths)),
                )
                if lengths[episode] >= 31
            ]
            rng.shuffle(episodes)
            chosen = None
            for episode in episodes:
                base = int(offsets[episode])
                starts = list(range(5, int(lengths[episode]) - 25))
                rng.shuffle(starts)
                for start in starts:
                    if (episode, start) in prior_pairs:
                        continue
                    goal_step = start + 25
                    initial = np.asarray(
                        handle["state"][base + start],
                        dtype=np.float64,
                    )
                    goal = np.asarray(
                        handle["state"][base + goal_step],
                        dtype=np.float64,
                    )
                    goal[4] %= 2 * np.pi
                    fingerprint = hashlib.sha256(
                        initial.round(8).tobytes()
                    ).hexdigest()
                    if fingerprint in prior_fingerprints:
                        continue
                    actions = np.asarray(
                        handle["action"][
                            base + start : base + goal_step
                        ],
                        dtype=np.float32,
                    )
                    success, first = path_result(
                        initial, goal, actions, start
                    )
                    if not success:
                        continue
                    chosen = {
                        "scene_id": (
                            f"top1confirm_{len(accepted):03d}_"
                            f"demo{demo:03d}_tr{episode:05d}_s{start:04d}"
                        ),
                        "original_demo_id": demo,
                        "official_trajectory_id": episode,
                        "start_step": start,
                        "goal_step": goal_step,
                        "goal_offset": 25,
                        "seed": start,
                        "initial_state": initial.tolist(),
                        "goal_state": goal.tolist(),
                        "demo_action_first_success_step": first,
                        "demo_path_success": 1,
                        "novelty_scope": "NEW_TRAJECTORY_START_PAIR",
                        "fingerprint": fingerprint,
                    }
                    prior_pairs.add((episode, start))
                    prior_fingerprints.add(fingerprint)
                    break
                if chosen is not None:
                    break
            if chosen is not None:
                accepted.append(chosen)
            if len(accepted) == TARGET:
                break
    if len(accepted) != TARGET:
        raise RuntimeError(f"accepted {len(accepted)} of {TARGET}")
    manifest = {
        "classification": "TOP1_MEAN_INDEPENDENT_CONFIRMATION",
        "scene_count": len(accepted),
        "seed": SEED,
        "goal_offset": 25,
        "task_budget_env_steps": 50,
        "prior_pair_overlap": 0,
        "prior_fingerprint_overlap": 0,
        "scene_fingerprint_sha256": hashlib.sha256(
            "\n".join(
                sorted(
                    f"{scene['official_trajectory_id']}:"
                    f"{scene['start_step']}:{scene['fingerprint']}"
                    for scene in accepted
                )
            ).encode("utf-8")
        ).hexdigest(),
        "scenes": accepted,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in manifest.items() if key != "scenes"},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
