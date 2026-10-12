"""Post-hoc paired search progression and residual-case audit of exported CEM evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def paired(values):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261013)
    boot = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return dict(n=len(x), mean=float(x.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())


def analyze(summary, run):
    groups = summary['groups']
    final = groups['without_expert']['25']['scenes']
    coverage = [r for r in final if r['coverage']]
    delta = [r['realized']['success'] - r['predicted']['success'] for r in final]
    residuals = []
    for r in final:
        if not r['coverage'] or r['realized']['success'] == 1:
            continue
        i = r['scene']
        folders = [p for p in (run / f'scene-{i:03d}').glob('replay-*')
                   if p.is_dir() and (p / 'result.json').exists()
                   and json.loads((p / 'result.json').read_text()).get('completed')]
        assert len(folders) == 1
        folder = folders[0]
        rows = [x for x in json.loads((folder / 'measurements.json').read_text())
                if x['step'] == 25 and x['candidate'] != 'expert']
        states = [x for group in json.loads((folder / 'physical_states.json').read_text()) for x in group]
        selected = []
        for j in r['realized']['indices']:
            x = rows[j]
            trace = [s for s in states if s['candidate'] == x['candidate']]
            selected.append(dict(candidate=x['candidate'], distance_m=x['actual_distance_m'],
                                 margin_m=x['actual_distance_m']-.04,
                                 success_steps=[s['step'] for s in trace if s['distance_m'] <= .04],
                                 actual_goal_cost=x['actual_goal_cost']))
        good = sorted([x for x in rows if x['endpoint_success']], key=lambda x:x['actual_goal_cost'])[0]
        residuals.append(dict(scene=i, selected=selected, best_success_by_realized_cost=good))
    progress = {}
    for metric in ['predicted_cost', 'realized_cost', 'distance_m', 'candidate_success']:
        # Ten iterations per region, two uniformly sampled candidates per iteration.
        means = {}
        for region, indices in [('early', range(10)), ('late', range(20,30))]:
            means[region] = np.array([[r[metric] for r in summary['iteration_diagnostics'][t]['scenes']]
                                     for t in indices]).mean(0)
        progress[metric] = dict(early=float(means['early'].mean()), late=float(means['late'].mean()),
                               late_minus_early=paired(means['late']-means['early']))
    return dict(scope='Post-hoc diagnostic; pointwise intervals, no tuning or causal identification',
                selection_changes=dict(gained=[r['scene'] for r,d in zip(final,delta) if d>0],
                                       lost=[r['scene'] for r,d in zip(final,delta) if d<0]),
                covered_only=dict(n=len(coverage), predicted_success=sum(r['predicted']['success'] for r in coverage),
                                  realized_success=sum(r['realized']['success'] for r in coverage)),
                residuals=residuals, search_progression=progress)


if __name__ == '__main__':
    p=argparse.ArgumentParser(__doc__)
    for k in ['summary','run','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args(); raw=a.summary.read_bytes(); summary=json.loads(raw)
    out=analyze(summary,a.run)
    out['summary_sha256']=hashlib.sha256(raw).hexdigest()
    out['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with a.output.open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k!='residuals'},indent=2))
    print('residual scenes:',[r['scene'] for r in out['residuals']])
