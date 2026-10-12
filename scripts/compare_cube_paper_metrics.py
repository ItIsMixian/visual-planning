"""Recompute physical ranking diagnostics from archived candidate measurements.

This is an exploratory protocol comparison, not a reproduction of either paper:
the archive samples two candidates per CEM round, not 300 final-round plans.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from visual_planning.candidate_diagnostics import compare_candidate_costs


def metrics(rows):
    rows = sorted(rows, key=lambda r: r['candidate'])
    p, e, d = [np.array([r[k] for r in rows]) for k in
               ('predicted_goal_cost', 'actual_goal_cost', 'actual_distance_m')]
    result = compare_candidate_costs(p, e, d)
    result['coverage'] = bool(np.any(d <= .04))
    result['physical_unique'] = len(np.unique(d))
    result['physical_unique_mm'] = len(np.unique(np.round(d, 3)))
    result['physical_std_m'] = float(d.std())
    for label, costs in [('p', p), ('e', e)]:
        top = np.flatnonzero(costs == costs.min())
        result[label + '_success'] = float(np.mean(d[top] <= .04))
        for k in sorted(set([min(30, len(rows)), max(1, int(np.ceil(.1*len(rows))))])):
            result[f'{label}_top{k}_distance_m'] = float(d[np.argsort(costs, kind='stable')[:k]].mean())
    return result


def aggregate(records):
    result = {'n': len(records)}
    if not records:
        return result
    for key in records[0]:
        if isinstance(records[0][key], (dict, str, list)):
            continue
        values = np.array([r[key] for r in records if r[key] is not None], dtype=float)
        if not len(values):
            result[key] = {'defined': 0}
            continue
        rng = np.random.default_rng(20261011)
        boot = values[rng.integers(len(values), size=(10000, len(values)))].mean(1)
        result[key] = dict(defined=len(values), mean=float(values.mean()),
                           ci95=np.quantile(boot, [.025, .975]).tolist())
        if 'spearman' in key:
            result[key]['mean_undefined_as_zero'] = float(values.sum()/len(records))
    return result


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--bank-mode', choices=['mixed', 'final'], default='mixed')
    ap.add_argument('--expected-scenes', type=int, default=193)
    args = ap.parse_args()
    records, inputs = [], []
    for scene in sorted(args.run.glob('scene-*')):
        valid = [p for p in scene.glob('replay-*') if (p/'result.json').exists()
                 and json.loads((p/'result.json').read_text())['completed']]
        if len(valid) != 1:
            raise ValueError(f'Ambiguous replay: {scene}')
        path = valid[0]/'measurements.json'
        raw = path.read_bytes()
        rows = [r for r in json.loads(raw) if r['step']==25 and r['candidate']!='expert']
        count = 62 if args.bank_mode=='mixed' else 300
        assert len(rows)==count and len({r['candidate'] for r in rows})==count
        primary = 'mixed62' if args.bank_mode=='mixed' else 'final300'
        if args.bank_mode=='final':
            assert {r['candidate'] for r in rows}=={f'final_{j:03d}' for j in range(300)}
        pools = {primary: rows}
        for lo, hi in ([(0,10),(10,20),(20,30)] if args.bank_mode=='mixed' else []):
            pools[f'rounds_{lo}_{hi-1}'] = [r for r in rows if r['candidate'].startswith('cem_')
                and r['candidate']!='cem_final' and lo <= int(r['candidate'].split('_')[1]) < hi]
            assert len(pools[f'rounds_{lo}_{hi-1}']) == 20
        records.append(dict(scene=rows[0]['scene'], pools={k:metrics(v) for k,v in pools.items()}))
        inputs.append(dict(path=path.relative_to(args.run).as_posix(), sha256=hashlib.sha256(raw).hexdigest()))
    assert len(records)==args.expected_scenes
    summary = {pool: {group: aggregate([r['pools'][pool] for r in records
                   if group=='all' or r['pools'][primary]['coverage']==(group=='covered')])
                   for group in ['all','covered','uncovered']} for pool in records[0]['pools']}
    # Same-scene paired contrasts; exclude a scene if either stage is undefined.
    stage_pairs = []
    for r in (records if args.bank_mode=='mixed' else []):
        early, late = [r['pools'][k] for k in ('rounds_0_9', 'rounds_20_29')]
        keys = ['predicted_vs_physical_spearman', 'realized_vs_physical_spearman']
        if all(early[k] is not None and late[k] is not None for k in keys):
            stage_pairs.append({k:late[k]-early[k] for k in keys})
    if args.bank_mode=='mixed' and len(records)==193:
        assert sum(r['pools']['mixed62']['coverage'] for r in records)==115
        assert sum(r['pools']['mixed62']['p_success'] for r in records)==79
        assert sum(r['pools']['mixed62']['e_success'] for r in records)==108
    args.output.mkdir(parents=True, exist_ok=False)
    out = dict(complete=True, bank_mode=args.bank_mode, threshold_m=.04,
               scope='Fixed candidate diagnostic; no closed-loop success claim. Final mode matches candidate count, not all paper protocols.',
               bootstrap='10000 episode resamples; exploratory unadjusted 95% intervals',
               undefined_rank='Excluded; defined count reported. Paper A uses zero instead.',
               elite_ties='Stable candidate-name order, not original paper candidate-index order',
               late_minus_early_common_scenes=aggregate(stage_pairs),
               summary=summary, scenes=records, input_hashes=inputs,
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'metrics.json').write_text(json.dumps(out, indent=2, allow_nan=False), encoding='utf-8')
    for pool, groups in summary.items():
        for group, s in groups.items():
            if not s['n']:
                continue
            print(pool, group, {k:s[k] for k in ['n','predicted_vs_physical_spearman',
                'realized_vs_physical_spearman','physical_unique','physical_unique_mm','physical_std_m','e_success']})


if __name__=='__main__':
    main()
