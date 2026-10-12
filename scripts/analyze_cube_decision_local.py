"""Decision-local diagnostics on completed, immutable Cube candidate replays.

This analysis uses real outcomes only for diagnosis. It neither generates actions
nor changes the model. Shortlists are always selected by predicted score; P and E
are compared on identical IDs. Horizons are action prefixes with the SAME +25 goal.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from compare_cube_paper_metrics import aggregate
from analyze_cube_selection_mechanism import selection, HORIZONS
from visual_planning.candidate_diagnostics import compare_candidate_costs


def inversion(costs, success):
    """Strict bad-before-good ordering; ties reported separately, not as errors."""
    good, bad = costs[success], costs[~success]
    if not len(good) or not len(bad):
        return None, None
    gaps = bad[:, None] - good[None, :]
    return float((gaps < 0).mean()), float((gaps == 0).mean())


def bank_metrics(p, e, d):
    rank = compare_candidate_costs(p, e, d)
    success = d <= .04
    out = {k: v for k, v in rank.items() if k.endswith('spearman')}
    out.update(coverage=bool(success.any()), physical_range_m=float(np.ptp(d)),
               physical_std_m=float(d.std()), physical_unique=len(np.unique(d)),
               physical_unique_mm=len(np.unique(np.round(d, 3))),
               success_fraction=float(success.mean()), oracle_distance_m=float(d.min()))
    for name, cost in [('p', p), ('e', e)]:
        chosen = selection(cost, d)
        inv, ties = inversion(cost, success)
        out.update({name+'_success': chosen['success'],
                    name+'_regret_m': chosen['distance_m']-float(d.min()),
                    name+'_distance_m': chosen['distance_m'],
                    name+'_tie_count': len(chosen['indices']),
                    name+'_inversion': inv, name+'_pair_ties': ties,
                    name+'_top30_distance_m': float(d[np.argsort(cost, kind='stable')[:min(30,len(d))]].mean())})
    out['e_minus_p_success'] = out['e_success']-out['p_success']
    out['p_minus_e_regret_m'] = out['p_regret_m']-out['e_regret_m']
    out['p_minus_e_inversion'] = (out['p_inversion']-out['e_inversion']
                                   if out['p_inversion'] is not None else None)
    error = p-e  # negative = prediction is too optimistic in latent cost units
    selected = {'p_selected': np.flatnonzero(p==p.min()),
                'e_selected': np.flatnonzero(e==e.min()),
                'physical_best': np.flatnonzero(d==d.min()),
                'uniform_random_expectation': np.arange(len(d))}
    for name, idx in selected.items():
        out[name+'_score_error'] = float(error[idx].mean())
        out[name+'_optimistic_fraction'] = float((error[idx]<0).mean())
    out['selected_minus_uniform_score_error'] = float(error[selected['p_selected']].mean()-error.mean())
    out['candidate_score_error_std'] = float(error.std())
    return out


def analyze_rows(rows, *, subset_size=62, subset_repeats=32, seed=20261011):
    lookup = {(r['candidate'],r['step']):r for r in rows}
    if len(lookup)!=len(rows):
        raise ValueError('Duplicate candidate/time rows')
    names = sorted({r['candidate'] for r in rows})
    if set(lookup)!={(n,h) for n in names for h in HORIZONS}:
        raise ValueError('Incomplete candidate/time grid')
    if len({r['scene'] for r in rows})!=1:
        raise ValueError('Multiple scene IDs in one replay')
    for r in rows:
        if r['endpoint_success'] != (r['actual_distance_m'] <= .04):
            raise ValueError('Physical success does not match threshold')
    scene=int(rows[0]['scene'])
    hs={}
    for h in HORIZONS:
        rr=[lookup[n,h] for n in names]
        p,e,d=[np.array([r[k] for r in rr],dtype=float) for k in
               ('predicted_goal_cost','actual_goal_cost','actual_distance_m')]
        full=bank_metrics(p,e,d)
        order=np.argsort(p,kind='stable')
        shortlists={}
        for k in sorted(set([min(x,len(names)) for x in (4,8,16,30,len(names))])):
            idx=order[:k]
            metric=bank_metrics(p[idx],e[idx],d[idx])
            metric['boundary_tie']=bool(k<len(names) and p[order[k-1]]==p[order[k]])
            # Regret local to a shortlist differs from regret versus the full bank.
            metric['p_regret_full_bank_m']=metric['p_distance_m']-full['oracle_distance_m']
            metric['e_regret_full_bank_m']=metric['e_distance_m']-full['oracle_distance_m']
            metric['mixed_outcomes']=bool(np.any(d[idx]<=.04) and np.any(d[idx]>.04))
            shortlists[str(k)]=metric
        hs[str(h)]={'full':full,'shortlists':shortlists}
    f=hs['25']['full']
    if f['p_success'] not in (0,1) or f['e_success'] not in (0,1):
        group='mixed_selection_tie'
    elif not f['coverage']:
        group='no_success_candidate'
    elif f['p_success']:
        group='predicted_success'
    elif f['e_success']:
        group='prediction_failure_realized_success'
    else:
        group='both_fail_covered'
    # Per-scene repeated subset averages; repeats are NOT independent episodes.
    repeats=[]
    if subset_size and subset_repeats:
        if subset_size>len(names):
            raise ValueError('Subset larger than bank')
        rr=[lookup[n,25] for n in names]
        p,e,d=[np.array([r[k] for r in rr],dtype=float) for k in
               ('predicted_goal_cost','actual_goal_cost','actual_distance_m')]
        rng=np.random.default_rng(np.random.SeedSequence([seed,scene]))
        for _ in range(subset_repeats):
            idx=np.sort(rng.choice(len(names),size=subset_size,replace=False))
            m=bank_metrics(p[idx],e[idx],d[idx])
            repeats.append(m)
    subset={}
    if repeats:
        for key in repeats[0]:
            v=[r[key] for r in repeats if r[key] is not None]
            subset[key]=float(np.mean(v)) if v else None
            if 'spearman' in key:
                subset[key+'_defined_fraction']=len(v)/len(repeats)
    return {'scene':scene,'group':group,'reverse_failure':bool(f['p_success']==1 and f['e_success']==0),
            'horizons':hs,'subset_repeat_mean':subset}


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--bank-mode',choices=['mixed','final'],required=True)
    ap.add_argument('--expected-scenes',type=int,default=193)
    ap.add_argument('--subset-size',type=int,default=62)
    ap.add_argument('--subset-repeats',type=int,default=32)
    args=ap.parse_args()
    if args.output.exists():
        raise ValueError('Output must be fresh')
    records,inputs=[],[]
    for scene in sorted(args.run.glob('scene-*')):
        valid=[x for x in scene.glob('replay-*') if (x/'result.json').exists()
               and json.loads((x/'result.json').read_text())['completed']]
        if len(valid)!=1:
            raise ValueError(f'Missing/ambiguous completed replay: {scene}')
        path=valid[0]/'measurements.json';raw=path.read_bytes()
        rows=[r for r in json.loads(raw) if r['candidate']!='expert']
        names={r['candidate'] for r in rows}
        assert len(names)==(62 if args.bank_mode=='mixed' else 300)
        if args.bank_mode=='final':assert names=={f'final_{j:03d}' for j in range(300)}
        records.append(analyze_rows(rows,subset_size=args.subset_size,subset_repeats=args.subset_repeats))
        inputs.append({'path':path.relative_to(args.run).as_posix(),'sha256':hashlib.sha256(raw).hexdigest()})
    assert len(records)==args.expected_scenes
    assert len({r['scene'] for r in records})==len(records)
    groups=dict(Counter(r['group'] for r in records))
    summary={}
    for h in map(str,HORIZONS):
        summary[h]={'full':aggregate([r['horizons'][h]['full'] for r in records]),'shortlists':{}}
        for k in records[0]['horizons'][h]['shortlists']:
            rr=[r['horizons'][h]['shortlists'][k] for r in records]
            summary[h]['shortlists'][k]={
                'all':aggregate(rr),
                'mixed_outcomes':aggregate([x for x in rr if x['mixed_outcomes']])}
    subset_summary=aggregate([r['subset_repeat_mean'] for r in records]) if args.subset_repeats else {}
    files=[Path(__file__),Path(__file__).with_name('compare_cube_paper_metrics.py'),
           Path(__file__).with_name('analyze_cube_selection_mechanism.py')]
    import visual_planning.candidate_diagnostics as cd
    files.append(Path(cd.__file__))
    out={'complete':True,'bank_mode':args.bank_mode,'n':len(records),'threshold_m':.04,
         'groups':groups,'reverse_failure_ids':[r['scene'] for r in records if r['reverse_failure']],
         'protocol':{'goal_offset':25,'prefix_steps':list(HORIZONS),'shortlists':'Predicted-cost top-k; shared IDs for P and E',
             'tie_policy':'Exact selection ties: outcome mean; shortlist boundary: stable candidate ID order, flagged',
             'regret':'Metres relative to best candidate in named bank; physical best ties retained',
             'score_error':'P-E, negative is optimistic; latent units only within same model',
             'uniform_random':'Exact expectation over all candidates, no Monte Carlo noise',
             'bootstrap':'10000 scene resamples, unadjusted exploratory CI; subset repeats averaged per scene',
             'subset_size':args.subset_size,'subset_repeats':args.subset_repeats,'seed':20261011,
             'limitations':'Development scenes; no causal claim from shortlist correlation or selection bias; no closed-loop evaluation'},
         'summary':summary,'subset_summary':subset_summary,'scenes':records,'input_hashes':inputs,
         'code_hashes':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in files},
         'versions':{'python':platform.python_version(),'numpy':np.__version__}}
    args.output.mkdir(parents=True)
    (args.output/'metrics.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'complete':True,'n':len(records),'groups':groups,'reverse_failure_ids':out['reverse_failure_ids']}))


if __name__=='__main__':main()
