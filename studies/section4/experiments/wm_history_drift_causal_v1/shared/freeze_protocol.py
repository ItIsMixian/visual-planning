"""Freeze development contexts and a new-window confirmation cohort."""

from __future__ import annotations

import hashlib
import json
import sys
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    DATASET,
    H300,
    H300_EVAL,
    H33,
    PROJECT,
    PREVIOUS_CROSSMODEL_CONFIRM,
    PREVIOUS_D60,
    PREVIOUS_NEW100,
    REPORT_ROOT,
    ensure_dir,
    guard_read,
    sha256,
    write_json_new,
)


RNG_SEED = 20261126
CLASSIFICATION = REPORT_ROOT / "source_inputs/H300_context_classification.csv"


def file_sha256(path):
    digest = hashlib.sha256()
    with guard_read(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scenario_list(path):
    payload = json.loads(guard_read(path).read_text(encoding="utf-8"))
    return payload.get("scenarios", payload.get("scenes", []))


def demo_path_succeeds(initial, goal, actions, seed):
    from stable_worldmodel.envs.pusht.env import PushT

    env = PushT()
    try:
        env.reset(
            seed=int(seed),
            options={"state": initial, "goal_state": goal},
        )
        ever = False
        first = -1
        observation = None
        for step, action in enumerate(actions):
            observation, _, terminated, _, _ = env.step(
                np.asarray(action, dtype=np.float32)
            )
            ever |= bool(terminated)
            if terminated and first < 0:
                first = step + 1
        final = np.asarray(observation["state"], dtype=np.float64)
        endpoint, _ = env.eval_state(goal, final)
        return bool(ever or endpoint), first, final
    finally:
        env.close()


def build_development():
    classification = pd.read_csv(guard_read(CLASSIFICATION))
    archive_coverage = []
    archive_both_fail_coverage = []
    for index in range(300):
        archive = np.load(
            guard_read(H300_EVAL / f"context_{index:03d}.npz"),
            allow_pickle=False,
        )
        success = np.asarray(archive["endpoint_success"], dtype=bool)
        archive_coverage.append(bool(success.any()))
        archive_both_fail_coverage.append(
            bool(success.any())
            and not bool(success[int(np.argmin(archive["P_l2"]))])
            and not bool(success[int(np.argmin(archive["E_l2"]))])
        )
    classification["coverage"] = archive_coverage
    classification["both_fail_with_coverage"] = archive_both_fail_coverage
    strata = [
        classification[
            (classification.native_P_success == 0)
            & (classification.native_E_success == 1)
        ],
        classification[
            (classification.dino_P_success == 0)
            & (classification.dino_E_success == 1)
        ],
        classification[
            ((classification.native_P_success == 1)
             & (classification.native_E_success == 0))
            | ((classification.dino_P_success == 1)
               & (classification.dino_E_success == 0))
        ],
        classification[
            (classification.native_P_success == 1)
            & (classification.native_E_success == 1)
            & (classification.dino_P_success == 1)
            & (classification.dino_E_success == 1)
        ],
        classification[classification.both_fail_with_coverage],
        classification[~classification.coverage],
    ]
    rng = np.random.default_rng(RNG_SEED)
    selected = []
    selected_set = set()
    for stratum in strata:
        candidates = [
            int(value)
            for value in stratum.context_index
            if int(value) not in selected_set
        ]
        rng.shuffle(candidates)
        for index in candidates[:5]:
            selected.append(index)
            selected_set.add(index)
    if len(selected) < 30:
        candidates = [
            int(value)
            for value in classification.context_index
            if int(value) not in selected_set
        ]
        rng.shuffle(candidates)
        selected.extend(candidates[: 30 - len(selected)])
    selected = selected[:30]
    scenarios = scenario_list(H300)
    return {
        "classification": "T1_MECHANISM_ENRICHED_DEVELOPMENT",
        "seed": RNG_SEED,
        "context_count": len(selected),
        "context_indices": selected,
        "strata_counts": {
            "native_P_fail_E_success": 5,
            "dino_P_fail_E_success": 5,
            "P_success_E_fail_either_model": 5,
            "both_model_common_success": 5,
            "both_fail_with_coverage": 5,
            "coverage_negative": 5,
        },
        "scenes": [scenarios[index] for index in selected],
        "candidate_source": "H300 fixed 62-action libraries",
        "purpose": "development only; not confirmation",
    }


def build_confirmation():
    previous = scenario_list(
        REPORT_ROOT / "source_inputs/previous_crossmodel_confirm.json"
    )
    previous_demos = {
        int(scene["original_demo_id"]) for scene in previous
    }
    prior_manifests = [
        H300,
        H33,
        REPORT_ROOT / "source_inputs/D60_scene_manifest.json",
        REPORT_ROOT / "source_inputs/NEW100_scene_manifest.json",
        REPORT_ROOT / "source_inputs/previous_crossmodel_confirm.json",
    ]
    prior_episodes = set()
    prior_pairs = set()
    for path in prior_manifests:
        for scene in scenario_list(path):
            episode = int(scene["official_trajectory_id"])
            prior_episodes.add(episode)
            if "start_step" in scene:
                prior_pairs.add((episode, int(scene["start_step"])))

    rng = np.random.default_rng(RNG_SEED + 1)
    all_demos = list(range(185))
    candidate_demos = [
        group for group in all_demos if group not in previous_demos
    ]
    rng.shuffle(candidate_demos)
    accepted = []
    with h5py.File(DATASET, "r") as handle:
        lengths = np.asarray(handle["ep_len"][:], dtype=np.int64)
        offsets = np.asarray(handle["ep_offset"][:], dtype=np.int64)
        for group in candidate_demos:
            episodes = [
                episode
                for episode in range(
                    int(group) * 101,
                    min((int(group) + 1) * 101, len(lengths)),
                )
                if episode not in prior_episodes and lengths[episode] >= 31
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
                    goal[4] = goal[4] % (2 * np.pi)
                    actions = np.asarray(
                        handle["action"][base + start : base + goal_step],
                        dtype=np.float32,
                    )
                    success, first, _ = demo_path_succeeds(
                        initial, goal, actions, start
                    )
                    if not success:
                        continue
                    chosen = {
                        "scene_id": (
                            f"histconfirm_{len(accepted):03d}_"
                            f"demo{int(group):03d}_tr{episode:05d}_s{start:04d}"
                        ),
                        "original_demo_id": int(group),
                        "official_trajectory_id": int(episode),
                        "start_step": int(start),
                        "goal_step": int(goal_step),
                        "goal_offset": 25,
                        "seed": int(start),
                        "initial_state": initial.tolist(),
                        "goal_state": goal.tolist(),
                        "demo_action_first_success_step": int(first),
                        "demo_path_success": 1,
                        "training_archive_member": True,
                        "model_training_membership": (
                            "PUBLIC_TRAIN_ARCHIVE_UNKNOWN_CHECKPOINT_EPOCHS"
                        ),
                        "novelty_scope": (
                            "NEW_TRAJECTORY_START_PAIR_NOT_NEW_DEMO"
                        ),
                    }
                    break
                if chosen is not None:
                    break
            if chosen is not None:
                accepted.append(chosen)
    if len(accepted) != 85:
        raise RuntimeError(f"expected 85 available demo groups, got {len(accepted)}")
    return {
        "classification": (
            "NEW_WINDOW_CONFIRMATION_NOT_NEW_DEMO_OR_TRAINING_HOLDOUT"
        ),
        "scene_count": len(accepted),
        "unique_original_demos": len(
            {scene["original_demo_id"] for scene in accepted}
        ),
        "planner_seeds": [42, 43, 44],
        "task_budget_env_steps": 50,
        "goal_offset": 25,
        "demo_selection_rule": (
            "All 85 original demos not present in the previous cross-model "
            "CONFIRM100 cohort; each contributes one new trajectory/start pair."
        ),
        "independence_limit": (
            "No demo-level unseen data remain in the 185-demo archive; every "
            "demo has appeared in H300 or H33. This cohort is new-window only."
        ),
        "scenes": accepted,
    }


def main():
    ensure_dir(REPORT_ROOT)
    development = build_development()
    write_json_new(
        REPORT_ROOT / "development_manifest.json",
        development,
    )
    confirmation = build_confirmation()
    write_json_new(
        REPORT_ROOT / "confirm_manifest.json",
        confirmation,
    )
    identity = {
        "classification": "G0_IDENTITY",
        "native_checkpoint_sha256": file_sha256(
            Path(
                os.environ["SECTION4_RESEARCH_ROOT"] + "/lewm_pusht_diagnosis_v1/checkpoints/"
                "quentinll_lewm-pusht/weights.pt"
            )
        ),
        "dino_checkpoint_sha256": file_sha256(
            Path(
                os.environ["SECTION4_RESEARCH_ROOT"] + "/dino_wm_diagnosis_v1/checkpoints/outputs/pusht/"
                "checkpoints/model_latest.pth"
            )
        ),
        "dataset_sha256": file_sha256(DATASET),
        "h300_sha256": file_sha256(H300),
        "h33_sha256": file_sha256(H33),
        "development_contexts": len(development["context_indices"]),
        "confirmation_scenes": len(confirmation["scenes"]),
        "confirmation_unique_demos": confirmation["unique_original_demos"],
    }
    write_json_new(REPORT_ROOT / "G0/identity.json", identity)
    print(json.dumps(identity, indent=2))


if __name__ == "__main__":
    main()
