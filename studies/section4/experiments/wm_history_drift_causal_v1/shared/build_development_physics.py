"""Build one physical replay cache shared by LeWM and DINO diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import stable_worldmodel as swm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    H300,
    H300_CANDIDATES,
    H300_EVAL,
    REPORT_ROOT,
    RUN_ROOT,
    ensure_dir,
    guard_read,
    guard_write,
    write_json_new,
)


def contact_labels(contacts):
    first = np.full(len(contacts), -1, dtype=np.int32)
    release = np.full(len(contacts), -1, dtype=np.int32)
    recontact = np.full(len(contacts), -1, dtype=np.int32)
    for candidate in range(len(contacts)):
        hit = np.flatnonzero(contacts[candidate] > 0)
        if not len(hit):
            continue
        first[candidate] = int(hit[0] + 1)
        after = np.flatnonzero(contacts[candidate, hit[0] + 1 :] == 0)
        if len(after):
            baseline = int(hit[0] + after[0] + 2)
            release[candidate] = baseline
            again = np.flatnonzero(contacts[candidate, baseline:] > 0)
            if len(again):
                recontact[candidate] = int(baseline + again[0] + 1)
    return first, release, recontact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="development_physics_v1")
    args = parser.parse_args()
    output = RUN_ROOT / "shared" / args.run_id
    ensure_dir(output)
    if any(output.iterdir()):
        raise FileExistsError(output)
    manifest = json.loads(
        guard_read(REPORT_ROOT / "development_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    indices = [int(value) for value in manifest["context_indices"]]
    scenarios = json.loads(
        guard_read(H300).read_text(encoding="utf-8")
    )["scenarios"]
    started = time.perf_counter()
    max_replay_error = 0.0
    for context_index in indices:
        scene = scenarios[context_index]
        archive = np.load(
            guard_read(H300_EVAL / f"context_{context_index:03d}.npz"),
            allow_pickle=False,
        )
        library = np.load(
            guard_read(
                H300_CANDIDATES / f"context_{context_index:03d}.npz"
            ),
            allow_pickle=False,
        )
        physical = np.asarray(
            library["candidate_actions_physical"], dtype=np.float32
        ).reshape(62, 25, 2)
        normalized = np.asarray(
            library["candidate_actions_normalized"], dtype=np.float32
        )
        world = swm.World(
            "swm/PushT-v1",
            num_envs=len(physical),
            image_shape=(224, 224),
            max_episode_steps=50,
        )
        world.reset(
            seed=[int(scene.get("seed", scene["start_step"]))] * len(physical),
            options=[
                {
                    "state": np.asarray(
                        scene["initial_state"], dtype=np.float64
                    ),
                    "goal_state": np.asarray(
                        scene["goal_state"], dtype=np.float64
                    ),
                }
            ]
            * len(physical),
        )
        initial_actual = np.asarray(
            world.infos["state"], dtype=np.float64
        )[:, -1].copy()
        initial_visual = np.asarray(
            world.infos["pixels"]
        )[:, -1].copy()
        goal_visual = np.asarray(world.infos["goal"]).copy()
        if goal_visual.ndim == 5:
            goal_visual = goal_visual[:, -1]
        frames = np.zeros(
            (len(physical), 6, 224, 224, 3), dtype=np.uint8
        )
        states = np.zeros((len(physical), 6, 7), dtype=np.float64)
        contacts = np.zeros((len(physical), 25), dtype=np.int32)
        frames[:, 0] = initial_visual
        states[:, 0] = initial_actual
        final = np.zeros((len(physical), 7), dtype=np.float64)
        for step in range(25):
            _, _, _, _, infos = world.envs.step(physical[:, step])
            contacts[:, step] = np.asarray(
                infos["n_contacts"], dtype=np.int32
            ).reshape(-1)
            final = np.asarray(infos["state"])[:, -1].copy()
            if (step + 1) % 5 == 0:
                macro = (step + 1) // 5
                states[:, macro] = final
                frames[:, macro] = np.asarray(infos["pixels"])[:, -1]
        world.close()
        archived_final = np.asarray(
            archive["candidate_final_states"], dtype=np.float64
        )
        replay_error = float(np.max(np.abs(final - archived_final)))
        max_replay_error = max(max_replay_error, replay_error)
        if replay_error > 1e-4:
            raise AssertionError(
                f"physical replay mismatch context {context_index}: "
                f"{replay_error}"
            )
        first, release, recontact = contact_labels(contacts)
        np.savez_compressed(
            guard_write(output / f"context_{context_index:03d}.npz"),
            context_index=np.asarray([context_index], dtype=np.int64),
            scenario_id=np.asarray([scene["scenario_id"]]),
            physical_actions=physical,
            normalized_actions=normalized,
            macro_frames=frames,
            macro_states=states,
            goal_frame=goal_visual[0],
            contacts=contacts,
            contact_blocks=contacts.reshape(len(physical), 5, 5).sum(axis=2),
            first_contact_step=first,
            contact_release_step=release,
            recontact_step=recontact,
            final_states=final,
            endpoint_success=archive["endpoint_success"].astype(bool),
            ever_success=archive["ever_success"].astype(bool),
            replay_max_state_error=np.asarray([replay_error]),
        )
        print(
            json.dumps(
                {
                    "context_index": context_index,
                    "coverage": int(
                        np.asarray(
                            archive["endpoint_success"], dtype=bool
                        ).any()
                    ),
                    "replay_error": replay_error,
                }
            ),
            flush=True,
        )
    write_json_new(
        output / "summary.json",
        {
            "classification": "SHARED_DEVELOPMENT_PHYSICAL_REPLAY",
            "contexts": len(indices),
            "candidate_count": 62,
            "environment_steps_per_candidate": 25,
            "max_replay_state_error": max_replay_error,
            "elapsed_seconds": time.perf_counter() - started,
        },
    )


if __name__ == "__main__":
    main()
