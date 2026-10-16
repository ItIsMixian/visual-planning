"""Exploratory paired ranking analysis of frozen Cube v2 real-future scores.

Candidates are paired within scenes; uncertainty is resampled at scene level.
No model execution, fitting, altered success threshold, or simulated replay.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_metrics(cost, success):
    cost=np.asarray(cost);success=np.asarray(success,dtype=bool)
    assert cost.ndim==success.ndim==1 and len(cost)==len(success)
    assert np.isfinite(cost).all()
    ties=np.flatnonzero(cost==cost.min())
    rate=float(success[ties].mean())
    result={'ties':ties.tolist(),'chosen_index':int(ties[0]),'success':rate,
            'mixed_label_tie':bool(0<rate<1),'coverage':bool(success.any())}
    if success.any():
        best=cost[success].min()
        result['best_success_rank']=[int((cost<best).sum()+1),int((cost<=best).sum())]
        if (~success).any():
            delta=cost[~success,None]-cost[None,success]
            result['failure_success_inversion']=float(((delta<0)+.5*(delta==0)).mean())
        else:result['failure_success_inversion']=None
    else:
        result['best_success_rank']=None;result['failure_success_inversion']=None
    return result


def load_scores(root):
    rows={};hashes={}
    for p in root.glob('worker-*/scene-*/scores.npz'):
        meta=p.parent/'result.json';m=json.loads(meta.read_text());sid=m['scene']
        assert m['completed'] and sid not in rows
        with np.load(p,allow_pickle=False) as z:
            assert z['E'].shape==(62,5) and z['success'].shape==(62,)
            c=z['E'][:,-1].copy();s=z['success'].astype(bool)
        rows[sid]={'cost':c,'labels':s,'meta':m,'metrics':rank_metrics(c,s)}
        hashes[str(p)]=digest(p);hashes[str(meta)]=digest(meta)
    return rows,hashes


def paired_ci(values, seed=20261015):
    a=np.asarray(values,dtype=float);assert len(a)
    ix=np.random.default_rng(seed).integers(0,len(a),(10000,len(a)))
    return {'n':len(a),'mean':float(a.mean()),'ci95':np.quantile(a[ix].mean(1),[.025,.975]).tolist()}


def analyze(left,right,physical=None):
    assert set(left)==set(right),'Scene sets must match'
    rows=[];cells={k:[] for k in ['both_success','lewm_only_success','jepa_only_success','both_fail','mixed_tie','no_coverage']}
    for sid in sorted(left):
        a,b=left[sid],right[sid]
        assert a['meta']['row']==b['meta']['row']
        assert a['meta']['action_sha256']==b['meta']['action_sha256']
        np.testing.assert_array_equal(a['labels'],b['labels'])
        x,y=a['metrics'],b['metrics']
        if not x['coverage']:cell='no_coverage'
        elif x['mixed_label_tie'] or y['mixed_label_tie']:cell='mixed_tie'
        elif x['success']==y['success']==1:cell='both_success'
        elif x['success']==1:cell='lewm_only_success'
        elif y['success']==1:cell='jepa_only_success'
        else:cell='both_fail'
        cells[cell].append(sid)
        row={'scene':sid,'row':a['meta']['row'],'coverage':x['coverage'],'cell':cell,'lewm':dict(x),'jepa':dict(y)}
        if physical is not None:
            pr=physical[sid];assert pr['action_sha256']==a['meta']['action_sha256']
            if 'row' in pr:assert pr['row']==a['meta']['row']
            d=np.array(pr['terminal_distance_m']);assert d.shape==(62,) and np.isfinite(d).all()
            np.testing.assert_array_equal(d<=.04,a['labels'])
            for label in ['lewm','jepa']:
                mm=row[label];t=np.array(mm['ties']);chosen=mm['chosen_index']
                mm.update(selected_distance_m=float(d[chosen]),tie_distance_range_m=[float(d[t].min()),float(d[t].max())],
                          min_candidate_distance_m=float(d.min()),distance_regret_m=float(d[chosen]-d.min()))
                if row['coverage'] and mm['success']<1:
                    bad=d[t][d[t]>.04]
                    mm['failure_distance_bins']={
                        '4_to_4.5cm':float(((bad>.04)&(bad<=.045)).mean()),
                        '4.5_to_5cm':float(((bad>.045)&(bad<=.05)).mean()),
                        '5_to_8cm':float(((bad>.05)&(bad<=.08)).mean()),
                        'over_8cm':float((bad>.08).mean())}
        rows.append(row)
    eligible=[r for r in rows if r['coverage']]
    result={'completed':True,'scene_count':len(rows),'covered_scene_count':len(eligible),'cells':cells,
            'cell_counts':{k:len(v) for k,v in cells.items()},'rows':rows,
            'jepa_minus_lewm_E_all_scenes':paired_ci([r['jepa']['success']-r['lewm']['success'] for r in rows]),
            'jepa_minus_lewm_E_covered':paired_ci([r['jepa']['success']-r['lewm']['success'] for r in eligible]),
            'physical_distances_available':physical is not None}
    for model in ['lewm','jepa']:
        failed=[r for r in eligible if r[model]['success']<1]
        inv=[r[model]['failure_success_inversion'] for r in eligible if r[model]['failure_success_inversion'] is not None]
        summary={'E_success_total':sum(r[model]['success'] for r in rows),'covered_failure_scene_ids':[r['scene'] for r in failed],
                 'failure_scene_count':len(failed),'inversion_scene_mean':paired_ci(inv) if inv else None,
                 'failure_best_success_rank_median':float(np.median([r[model]['best_success_rank'][0] for r in failed])) if failed else None,
                 'failures_with_success_in_top5':sum(r[model]['best_success_rank'][0]<=5 for r in failed)}
        if physical is not None and failed:
            distances=np.array([r[model]['selected_distance_m'] for r in failed])
            summary.update(failure_selected_distance_m={'median':float(np.median(distances)),'max':float(distances.max())},
                failure_bins={k:sum(r[model]['failure_distance_bins'][k] for r in failed) for k in failed[0][model]['failure_distance_bins']},
                deeply_reachable_failure_scenes=[r['scene'] for r in failed if r[model]['min_candidate_distance_m']<=.02],
                worst_scene_ids=[r['scene'] for r in sorted(failed,key=lambda r:(-r[model]['distance_regret_m'],r['scene']))[:5]])
        result[model]=summary
    return result


def main():
    p=argparse.ArgumentParser(__doc__)
    for key in ['lewm','jepa','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--physical',type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    left,h1=load_scores(a.lewm);right,h2=load_scores(a.jepa)
    physical=None
    if a.physical:
        data=json.loads(a.physical.read_text());physical={x['scene']:x for x in data['scenes']}
        assert set(physical)==set(left)
    result=analyze(left,right,physical)
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    (a.output/'provenance.json').write_text(json.dumps({'script_sha256':digest(Path(__file__)),
        'input_hashes':h1|h2,'physical_sha256':digest(a.physical) if a.physical else None,
        'statistics':'Exploratory;10000 scene bootstrap seed20261015;cohorts separate;exact-minimum ties',
        'interpretation':'Shared LeWM candidate bank; no model/encoder causal attribution; no threshold change'},indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows','cells']},indent=2))


if __name__=='__main__':main()
