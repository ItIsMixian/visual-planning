"""Episode-paired analysis of frozen native-search candidate audits."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from analyze_cube_metrics import selection

def summarize(records,protocol):
    ids=protocol['all_scene_ids'];groups={}
    for group in ['without_expert','with_expert','early','middle','late','final']:
        groups[group]={}
        for step in [5,10,15,20,25]:
            scenes=[]
            for i in ids:
                def include(name):
                    if group=='with_expert':return True
                    if group=='without_expert':return name!='expert'
                    if group=='final':return name=='cem_final'
                    if not name.startswith('cem_') or name=='cem_final':return False
                    t=int(name.split('_')[1]);return (0<=t<10 if group=='early' else 10<=t<20 if group=='middle' else 20<=t<30)
                rows=[r for r in records if r['scene']==i and r['step']==step and include(r['candidate'])]
                assert len(rows)==dict(without_expert=62,with_expert=63,early=20,middle=20,late=20,final=1)[group]
                d=np.array([r['actual_distance_m'] for r in rows]);p=np.array([r['predicted_goal_cost'] for r in rows]);a=np.array([r['actual_goal_cost'] for r in rows])
                scenes.append(dict(scene=i,coverage=bool((d<=.04).any()),anytime=any(r['success_by_step'] for r in rows),
                    min_distance_m=float(d.min()),predicted=selection(p,d),realized=selection(a,d)))
            delta=np.array([r['realized']['success']-r['predicted']['success'] for r in scenes]);rng=np.random.default_rng(20261013)
            boot=delta[rng.integers(0,len(ids),(10000,len(ids)))].mean(1)
            groups[group][str(step)]=dict(n=len(ids),coverage=sum(r['coverage'] for r in scenes),anytime_coverage=sum(r['anytime'] for r in scenes),
                predicted_success=sum(r['predicted']['success'] for r in scenes),realized_success=sum(r['realized']['success'] for r in scenes),
                paired_delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                predicted_regret_m=float(np.mean([r['predicted']['regret_m'] for r in scenes])),realized_regret_m=float(np.mean([r['realized']['regret_m'] for r in scenes])),scenes=scenes)
    strata={}
    final=groups['without_expert']['25']['scenes']
    for name,ii in protocol['strata'].items():
        rr=[r for r in final if r['scene'] in ii]
        strata[name]=dict(n=len(rr),covered=[r['scene'] for r in rr if r['coverage']],uncovered=[r['scene'] for r in rr if not r['coverage']],
            predicted_success=sum(r['predicted']['success'] for r in rr),realized_success=sum(r['realized']['success'] for r in rr))
    iterations=[]
    final_rows=[r for r in records if r['step']==25]
    for t in range(30):
        per_scene=[]
        for i in ids:
            rr=[r for r in final_rows if r['scene']==i and r['candidate'] in [f'cem_{t:02d}_0',f'cem_{t:02d}_1']]
            assert len(rr)==2
            per_scene.append(dict(scene=i,predicted_cost=float(np.mean([r['predicted_goal_cost'] for r in rr])),
                realized_cost=float(np.mean([r['actual_goal_cost'] for r in rr])),distance_m=float(np.mean([r['actual_distance_m'] for r in rr])),
                candidate_success=float(np.mean([r['endpoint_success'] for r in rr]))))
        iterations.append(dict(iteration=t,means={k:float(np.mean([r[k] for r in per_scene])) for k in ['predicted_cost','realized_cost','distance_m','candidate_success']},scenes=per_scene))
    return dict(groups=groups,strata=strata,iteration_diagnostics=iterations)

def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ['input','protocol','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();protocol=json.loads(a.protocol.read_text());records=[];hashes={}
    for i in protocol['all_scene_ids']:
        dirs=[x for x in (a.input/f'scene-{i:03d}').glob('replay-*') if x.is_dir() and (x/'result.json').exists() and json.loads((x/'result.json').read_text()).get('completed')]
        assert len(dirs)==1
        folder=dirs[0];f=folder/'measurements.json';rows=json.loads(f.read_text());assert len(rows)==63*5
        assert all(r['scene']==i for r in rows)
        assert len({(r['candidate'],r['step']) for r in rows})==len(rows)
        for x in [f,folder/'config.json',folder/'result.json',folder/'runner_provenance.json']:
            hashes[str(x.relative_to(a.input))]=hashlib.sha256(x.read_bytes()).hexdigest()
        records.extend(rows)
    assert len({(r['scene'],r['candidate'],r['step']) for r in records})==193*63*5
    out=summarize(records,protocol);out.update(complete=True,scope='Audited 60 search samples + final mean + zero, expert separated; not all 9000 sampled sequences, not closed-loop policy success',hashes=hashes)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'summary.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:{a:b for a,b in v['25'].items() if a!='scenes'} for k,v in out['groups'].items()},indent=2))

if __name__=='__main__':main()
