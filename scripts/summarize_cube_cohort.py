"""Summarize paired cohort results, keeping the episode as independent unit."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(root):
    records = {}
    elapsed = {}
    for arm in ['A', 'B']:
        for seed in [42, 43, 44]:
            key = (arm, seed)
            records[key], elapsed[key] = {}, 0.
            for batch in sorted((root / f'{arm}-seed{seed}').glob('batch-*')):
                if not batch.is_dir() or not (batch / 'result.json').exists():
                    continue
                result = json.loads((batch / 'result.json').read_text())
                if not result['completed']:
                    continue
                config = json.loads((batch / 'eval_config.json').read_text())
                assert config['seed'] == seed
                assert config['cem_steps'] == (30 if arm == 'A' else 6)
                assert config['receding_horizon'] == (5 if arm == 'A' else 1)
                assert config['action_bounds'] == 'projected' and result['action_steps'] == 50
                for s in json.loads((batch / 'scenes.json').read_text()):
                    i = s['cohort_scene']
                    assert i not in records[key]
                    records[key][i] = s
                elapsed[key] += result['elapsed_seconds']
    progress = {f'{a}-{s}': dict(completed=len(v), successes=sum(r['success'] for r in v.values()),
                                elapsed_seconds=elapsed[a,s]) for (a,s),v in records.items()}
    report = dict(progress=progress, complete=all(len(v) == 193 for v in records.values()),
                  scope='Initially unsuccessful frozen cohort; training exclusion unverified')
    if not report['complete']:
        report['interpretation'] = 'Incomplete; do not treat early batches as the final cohort result'
        return report
    ids = sorted(records['A',42])
    assert all(sorted(v) == ids for v in records.values())
    for i in ids:
        identities = {(v[i]['row'], v[i]['episode'], v[i]['reset_seed']) for v in records.values()}
        assert len(identities) == 1
    arrays = {a: np.array([[records[a,s][i]['success'] for s in [42,43,44]] for i in ids],dtype=float)
              for a in ['A','B']}
    d = (arrays['B'] - arrays['A']).mean(axis=1)
    rng = np.random.default_rng(20261011)
    bootstrap = d[rng.integers(0,193,size=(10000,193))].mean(axis=1)
    report.update(independent_episodes=193, rates={a:float(v.mean()) for a,v in arrays.items()},
                  paired_difference_B_minus_A=float(d.mean()),
                  paired_episode_bootstrap_95ci=np.quantile(bootstrap,[.025,.975]).tolist(),
                  seed_differences=(arrays['B']-arrays['A']).mean(axis=0).tolist(),
                  episodes_B_better=int((d>0).sum()), episodes_A_better=int((d<0).sum()),
                  episodes_tied=int((d==0).sum()))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    print(json.dumps(summarize(args.root),indent=2))
