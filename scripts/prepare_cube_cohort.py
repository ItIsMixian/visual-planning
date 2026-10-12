"""Freeze episode-uniform Cube diagnostic scenarios before planner outcomes exist."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def select_rows(episodes, steps, count, seed, excluded=(), offset=25):
    episodes, steps = np.asarray(episodes).reshape(-1), np.asarray(steps).reshape(-1)
    if len(episodes) != len(steps) or offset < 1:
        raise ValueError('Invalid episode/step metadata')
    rows = np.arange(max(0, len(steps) - offset))
    valid = rows[(episodes[rows] == episodes[rows + offset]) &
                 (steps[rows + offset] == steps[rows] + offset)]
    valid = valid[~np.isin(episodes[valid], list(excluded))]
    ids = np.unique(episodes[valid])
    if count < 1 or count > len(ids):
        raise ValueError('Not enough eligible distinct episodes')
    rng = np.random.default_rng(seed)
    selected = [int(rng.choice(valid[episodes[valid] == ep]))
                for ep in rng.choice(ids, count, replace=False)]
    return np.asarray(sorted(selected), dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--exclude-selection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=300)
    parser.add_argument('--seed', type=int, default=20261009)
    args = parser.parse_args()
    import hdf5plugin  # noqa: F401
    import h5py
    excluded_bytes = args.exclude_selection.read_bytes()
    excluded = json.loads(excluded_bytes)['episodes']
    with h5py.File(args.dataset, 'r') as f:
        ep, steps = f['ep_idx'][:].reshape(-1), f['step_idx'][:].reshape(-1)
        rows = select_rows(ep, steps, args.count, args.seed, excluded)
        scenes = []
        for row in rows:
            goal = int(row) + 25
            # Check every intermediate row, not just the two endpoints.
            assert np.all(ep[row:goal + 1] == ep[row])
            np.testing.assert_array_equal(steps[row:goal + 1], np.arange(steps[row], steps[row] + 26))
            distance = float(np.linalg.norm(f['privileged_block_0_pos'][row] - f['privileged_block_0_pos'][goal]))
            assert np.isfinite(distance)
            band = 'initial_success' if distance <= .04 else ('4_to_10cm' if distance <= .10 else 'over_10cm')
            scenes.append(dict(scene=len(scenes), row=int(row), episode=int(ep[row]),
                               start_step=int(steps[row]), goal_row=goal,
                               initial_goal_distance_m=distance, distance_stratum=band))
    result = dict(schema_version=1, purpose='expanded in-dataset diagnostic; checkpoint training membership unverified',
                  sampling='uniform eligible episodes without replacement; one uniform eligible start per episode',
                  selection_seed=args.seed, cem_seeds=[42, 43, 44], goal_offset=25,
                  excluded_episodes=sorted(set(map(int, excluded))),
                  exclusion_sha256=hashlib.sha256(excluded_bytes).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  dataset_filename=args.dataset.name, dataset_bytes=args.dataset.stat().st_size,
                  dataset_hf_revision='02a19a67a0dc8c9d6215f89c19e0a597691e152a',
                  metadata_sha256=hashlib.sha256(ep.tobytes() + steps.tobytes()).hexdigest(),
                  eval_rows=rows.tolist(), episodes=[s['episode'] for s in scenes],
                  steps=[s['start_step'] for s in scenes], scenes=scenes)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'selection.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    summary = dict(scenes=len(scenes), unique_episodes=len(set(result['episodes'])),
                   strata={band: sum(s['distance_stratum'] == band for s in scenes)
                           for band in ['initial_success', '4_to_10cm', 'over_10cm']},
                   selection_sha256=hashlib.sha256((args.output / 'selection.json').read_bytes()).hexdigest())
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
