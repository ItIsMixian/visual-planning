"""Analyze saved fixed-bank measurements; no simulation or model updates.

Reuses visual_planning.candidate_diagnostics for tie-aware per-scene ranking.
Input: directory containing measurements*.json downloaded from the 20 batches.
"""
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
from visual_planning.candidate_diagnostics import compare_candidate_costs


def describe(rows):
    p, a, d = (np.array([r[k] for r in rows]) for k in
               ('predicted_goal_cost', 'actual_goal_cost', 'actual_distance_m'))
    result = compare_candidate_costs(p, a, d)
    ok = d <= .04
    pi, ai = np.flatnonzero(p == p.min()), np.flatnonzero(a == a.min())
    result.update(scene=rows[0]['scene'], bank_success=bool(ok.any()),
                  predicted_success=float(ok[pi].mean()), realized_success=float(ok[ai].mean()),
                  prediction_error=float(np.mean([r['prediction_error'] for r in rows])),
                  persistence_error=float(np.mean([r['persistence_error'] for r in rows])))
    # All tied successful comparators and predicted choices are retained.
    errors = []
    if ok.any():
        good = np.flatnonzero(ok & (a == a[ok].min()))
        for i in pi:
            if ok[i]:
                continue
            for j in good:
                errors.append(dict(bad_candidate=rows[i]['candidate'], good_candidate=rows[j]['candidate'],
                                   bad_cost_error=float(p[i]-a[i]), good_cost_error=float(p[j]-a[j]),
                                   actual_bad_minus_good=float(a[i]-a[j]),
                                   predicted_bad_minus_good=float(p[i]-p[j]),
                                   realized_prefers_good=bool(a[j]<a[i])))
    result['failed_selection_pairs'] = errors
    if ok.any() and result['realized_success'] < 1:
        result['residual_candidates'] = [dict(r, selected_by_realized=bool(i in ai),
                                             success_margin_m=float(.04-d[i])) for i,r in enumerate(rows)]
    return result


def aggregate(scenes):
    delta=np.array([s['realized_success']-s['predicted_success'] for s in scenes])
    rng=np.random.default_rng(20261013)
    boot=delta[rng.integers(0,len(scenes),(10000,len(scenes)))].mean(axis=1)
    result=dict(n=len(scenes), bank_successes=sum(s['bank_success'] for s in scenes),
                predicted_successes=sum(s['predicted_success'] for s in scenes),
                realized_successes=sum(s['realized_success'] for s in scenes),
                success_delta=float(delta.mean()), ci95=np.quantile(boot,[.025,.975]).tolist())
    for field in ('prediction_error','persistence_error','predicted_vs_realized_spearman'):
        vals=[s[field] for s in scenes if s[field] is not None]
        result[field+'_mean']=float(np.mean(vals)) if vals else None
        result[field+'_defined_n']=len(vals)
    for name in ('predicted','realized'):
        result[name+'_regret_m']=float(np.mean([s[name+'_selection']['physical_regret_mean'] for s in scenes]))
    result['prediction_better_than_persistence_scenes']=sum(s['prediction_error']<s['persistence_error'] for s in scenes)
    return result


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    reference=json.loads(args.reference.read_text())
    ids=sorted(s['scene'] for s in reference['groups']['with_expert']['scenes'])
    names=set(reference['groups']['with_expert']['scenes'][0]['candidates'])
    expected={(s,c,h) for s in ids for c in names for h in (5,10,15,20,25)}
    records={}; sources=[]
    for file in sorted(args.input.glob('measurements*.json')):
        raw=file.read_bytes(); rows=json.loads(raw)
        for r in rows:
            key=(r['scene'],r['candidate'],r['step'])
            if key in records:
                raise ValueError(f'Duplicate measurement: {key}')
            records[key]=r
        sources.append(dict(file=file.name,sha256=hashlib.sha256(raw).hexdigest(),rows=len(rows)))
    if set(records)!=expected:
        raise ValueError(f'Missing {len(expected-set(records))}; unexpected {len(set(records)-expected)}')
    for r in records.values():
        assert all(np.isfinite(r[k]) for k in ('predicted_goal_cost','actual_goal_cost','actual_distance_m','prediction_error','persistence_error'))
        assert bool(r['endpoint_success']) == (r['actual_distance_m']<=.04)
    groups={}
    for group in ('without_expert','with_expert'):
        horizons={}
        for h in (5,10,15,20,25):
            scenes=[describe([records[s,c,h] for c in sorted(names) if group=='with_expert' or c!='expert']) for s in ids]
            horizons[str(h)]={'aggregate':aggregate(scenes),'scenes':scenes}
        final=horizons['25']['aggregate']; ref=reference['groups'][group]
        for actual,wanted in [(final['predicted_successes']/len(ids),ref['predicted_selected_success_rate']),
                              (final['realized_successes']/len(ids),ref['realized_selected_success_rate']),
                              (final['bank_successes']/len(ids),ref['bank_endpoint_success_rate']),
                              (final['predicted_regret_m'],ref['predicted_mean_regret_m']),
                              (final['realized_regret_m'],ref['realized_mean_regret_m'])]:
            np.testing.assert_allclose(actual,wanted,rtol=1e-10,atol=1e-12)
        groups[group]=horizons
    args.output.mkdir(parents=True,exist_ok=False)
    for src in sources: shutil.copy2(args.input/src['file'],args.output/src['file'])
    result=dict(complete=True,reference_endpoint_reproduced=True,measurement_count=len(records),
                input_hashes=sources,reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                python=platform.python_version(),numpy=np.__version__,
                git_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                git_status=subprocess.check_output(['git','status','--short'],text=True),groups=groups)
    (args.output/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({g:{h:v['aggregate'] for h,v in hs.items()} for g,hs in groups.items()},indent=2))


if __name__=='__main__': main()
