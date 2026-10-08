"""CPU A-B-A replay check; does not evaluate a trained model."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from visual_planning.pusht_replay import canonical_reset_seed, canonicalize_unrecorded_dynamics, episode_end_for_row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 100, 1000, 10000, 100000])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(data=str(args.data.resolve()), rows=args.rows, horizon=5, goal_offset=25,
                  resolution=224, protocol_seed=3072, hidden_velocity="zero completion")
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    root = Path(__file__).resolve().parents[1]
    code = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for key, command in [("revision", ["rev-parse", "HEAD"]), ("status", ["status", "--porcelain"])]:
        proc = subprocess.run(["git", "-C", str(root), *command], capture_output=True, text=True)
        code[key] = proc.stdout.strip() if proc.returncode == 0 else "unavailable"
    (args.output / "code.json").write_text(json.dumps(code, indent=2))
    (args.output / "requirements.txt").write_text("\n".join(sorted(
        f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())) + "\n")
    try:
        result = audit(args.data, args.rows)
    except Exception:
        (args.output / "failure.txt").write_text(traceback.format_exc())
        raise
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


def audit(path, rows):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import h5py
    import hdf5plugin  # noqa: F401
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401
    cases, skipped = [], []
    env = gym.make("swm/PushT-v1", resolution=224, render_mode="rgb_array")
    try:
        with h5py.File(path, "r") as source:
            assert all(k in source for k in ["state", "action", "pixels", "ep_offset", "ep_len"])
            offsets, lengths = source["ep_offset"][:], source["ep_len"][:]
            def reset(row, goal):
                stored_seed = int(source["seed"][row]) if "seed" in source else None
                seed, _ = canonical_reset_seed(stored_seed, protocol_seed=3072, source_row=row)
                columns = [k for k in source if k.startswith("variation.")]
                options = {}
                if columns:
                    options = {"variation": [k[10:] for k in columns],
                               "variation_values": {k[10:]: np.asarray(source[k][row]).item() for k in columns}}
                env.reset(seed=seed, options=options)
                u = env.unwrapped
                state = np.asarray(source["state"][row], dtype=np.float64)
                u._set_state(state.copy())
                canonicalize_unrecorded_dynamics(u, state)
                u._set_goal_state(np.asarray(source["state"][goal], dtype=np.float64).copy())
                u.latest_action = None
                return np.asarray(env.render()).copy()

            def branch(row, actions):
                initial = reset(row, row + 25)
                for action in actions:
                    observation, _, _, _, _ = env.step(action)
                return np.asarray(observation["state"]).copy(), np.asarray(env.render()).copy(), initial

            for row in rows:
                if not 0 <= row < len(source["state"]):
                    skipped.append(dict(row=row, reason="out of range")); continue
                end = episode_end_for_row(row, offsets, lengths)
                if row + 25 >= end:
                    skipped.append(dict(row=row, reason="goal crosses episode")); continue
                actions = np.asarray(source["action"][row:row + 5], dtype=np.float32)
                a, pixels_a, initial = branch(row, actions)
                branch(row, actions[::-1].copy())
                b, pixels_b, _ = branch(row, actions)
                cases.append(dict(row=row, state_max_abs=float(np.max(np.abs(a-b))),
                    pixel_max_abs=int(np.max(np.abs(pixels_a.astype(np.int16)-pixels_b.astype(np.int16)))),
                    context_pixel_mae=float(np.mean(np.abs(initial.astype(np.float32)-source["pixels"][row].astype(np.float32))))))
    finally:
        env.close()
    return dict(passed=bool(cases) and all(c["state_max_abs"] <= 1e-8 and c["pixel_max_abs"] == 0 for c in cases),
                scope="A-B-A determinism only; not exact historical trajectory reconstruction",
                cases=cases, skipped=skipped, data_bytes=path.stat().st_size,
                versions={k: metadata.version(k) for k in ["stable-worldmodel", "gymnasium", "pygame", "pymunk", "numpy"]})


if __name__ == "__main__":
    main()
