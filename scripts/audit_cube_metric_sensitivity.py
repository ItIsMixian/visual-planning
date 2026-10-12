"""Frozen-cohort physical precision and success-threshold sensitivity analysis."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from compare_cube_paper_metrics import aggregate
from analyze_cube_selection_mechanism import selection


def stopping_labels(rows):
    rr=[r for r in rows if r['step']==25]
    d=np.array([r['actual_distance_m'] for r in rr])
    endpoint=d<=.04;anytime=np.array([r['success_by_step'] for r in rr],dtype=bool)
    assert not np.any(endpoint & ~anytime)
    out={}
    for method,key in [('p','predicted_goal_cost'),('teacher','teacher_goal_cost'),('e','actual_goal_cost')]:
        costs=np.array([r[key] for r in rr]);chosen=costs==costs.min()
        out[method+'_endpoint']=float(endpoint[chosen].mean())
        out[method+'_anytime']=float(anytime[chosen].mean())
        out[method+'_arrived_then_left']=float((anytime[chosen]&~endpoint[chosen]).mean())
    out.update(oracle_endpoint=bool(endpoint.any()),oracle_anytime=bool(anytime.any()))
    return out


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--teacher-run',type=Path,help='Optional verified teacher records for stopping-label audit')
    args=ap.parse_args()
    if args.output.exists():raise ValueError('Fresh output required')
    records=[];hashes=[]
    for scene in sorted(args.run.glob('scene-*')):
        dirs=[p for p in scene.glob('replay-*') if (p/'result.json').exists()
              and json.loads((p/'result.json').read_text())['completed']]
        assert len(dirs)==1
        f=dirs[0]/'measurements.json';raw=f.read_bytes()
        rr=sorted([x for x in json.loads(raw) if x['step']==25],key=lambda x:x['candidate'])
        assert [r['candidate'] for r in rr]==[f'final_{j:03d}' for j in range(300)]
        p,e,d=[np.array([r[k] for r in rr]) for k in ['predicted_goal_cost','actual_goal_cost','actual_distance_m']]
        ip=np.flatnonzero(p==p.min());ie=np.flatnonzero(e==e.min());s={'scene':rr[0]['scene']}
        for tol in [0,.0001,.001]:
            q=d if tol==0 else np.round(d/tol)
            for label,cost in [('p',p),('e',e)]:
                s[f'{label}_spearman_resolution_{tol}']=None if np.ptp(q)==0 or np.ptp(cost)==0 else float(spearmanr(cost,q).statistic)
        for t in [.02,.04,.06]:
            s[f'p_success_{t}']=float((d[ip]<=t).mean());s[f'e_success_{t}']=float((d[ie]<=t).mean())
            s[f'coverage_{t}']=bool((d<=t).any())
            s[f'e_minus_p_success_{t}']=s[f'e_success_{t}']-s[f'p_success_{t}']
        records.append(s);hashes.append({'path':str(f.relative_to(args.run)),'sha256':hashlib.sha256(raw).hexdigest()})
    assert len(records)==193 and len({r['scene'] for r in records})==193
    summary=aggregate([{k:v for k,v in r.items() if k!='scene'} for r in records])
    args.output.mkdir(parents=True)
    out={'complete':True,'scope':'Same original193 scenes and final300 candidates. No cohort reselection at alternative thresholds. Primary threshold remains4cm; exploratory sensitivity only. Rounding physical costs does not change P/E-selected actions.',
         'summary':summary,'scenes':records,'input_hashes':hashes,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.teacher_run:
        stopping=[];seen=set()
        for f in sorted(args.teacher_run.glob('shard-*/scene-*.json')):
            raw=f.read_bytes();r=json.loads(raw);assert r['completed'] and r['scene'] not in seen
            assert len(r['rows'])==1500
            seen.add(r['scene']);stopping.append(dict(scene=r['scene'],metrics=stopping_labels(r['rows'])))
            out['input_hashes'].append({'path':str(f),'sha256':hashlib.sha256(raw).hexdigest()})
        assert seen=={r['scene'] for r in records}
        out['stopping_labels']={'scope':'Same terminal-score selected IDs, different success labels. Not an early-stopping planner evaluation; actual success labels are privileged.',
                                'summary':aggregate([r['metrics'] for r in stopping]),'scenes':stopping}
    (args.output/'metrics.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(summary))


if __name__=='__main__':main()
