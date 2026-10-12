"""Validate every fresh candidate and aggregate scene-paired P/T/E outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from analyze_cube_metrics import selection


def ci(values,seed):
    values=np.asarray(values,dtype=float);rng=np.random.default_rng(seed)
    samples=values[rng.integers(0,len(values),(10000,len(values)))].mean(1)
    return {'mean':float(values.mean()),'ci95':np.quantile(samples,[.025,.975]).tolist()}


def main():
    p=argparse.ArgumentParser(__doc__)
    for key in ['run','prepared','protocol','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    protocol=json.loads(a.protocol.read_text());sha=hashlib.sha256(a.protocol.read_bytes()).hexdigest()
    selected=json.loads((a.prepared/'selection.json').read_text());assert selected['protocol_sha256']==sha
    names=[f'cem_{t:02d}_{j}' for t in range(30) for j in range(2)]+['cem_final','zero']
    records=[];inputs=[]
    for scene in selected['all_scene_ids']:
        folder=a.run/f'scene-{scene:03d}'
        def done(stage):
            fs=[p for p in folder.glob(stage+'-*') if (p/'result.json').exists() and json.loads((p/'result.json').read_text()).get('completed')]
            assert len(fs)==1,(scene,stage);return fs[0]
        capture,replay,teacher=[done(s) for s in ['capture','replay','teacher']]
        c=json.loads((capture/'config.json').read_text());assert c['candidates']==names and c['scene_ids']==[scene]
        bank=np.load(capture/'candidate_actions.npy');np.testing.assert_array_equal(bank,np.load(replay/'candidate_actions.npy'))
        assert bank.shape==(1,62,25,5) and np.isfinite(bank).all() and (abs(bank)<=1+1e-6).all()
        original=json.loads((replay/'measurements.json').read_text());assert len(original)==310
        actual={ (r['candidate'],r['step']):r for r in original};assert len(actual)==310
        states=[r for group in json.loads((replay/'physical_states.json').read_text()) for r in group]
        physics={(r['candidate'],r['step']):r for r in states};assert len(physics)==1550
        t=json.loads((teacher/f'scene-{scene:03d}.json').read_text());assert t['completed'] and t['free_rollout_reproduced'] and t['first_step_equal']
        assert len(t['rows'])==310
        for row in t['rows']:
            old=actual[row['candidate'],row['step']]
            for k,v in old.items():assert row[k]==v,(scene,k)
            state=physics[row['candidate'],row['step']]
            assert row['actual_distance_m']==state['distance_m']
            assert row['endpoint_success']==(state['distance_m']<=.04)
        final={r['candidate']:r for r in t['rows'] if r['step']==25};d=np.array([final[n]['actual_distance_m'] for n in names])
        pc=np.array([final[n]['predicted_goal_cost'] for n in names]);np.testing.assert_allclose(pc,c['captured_costs'][0],rtol=2e-4,atol=.003)
        scores={k:selection(np.array([final[n][field] for n in names]),d) for k,field in [('P','predicted_goal_cost'),('T','teacher_goal_cost'),('E','actual_goal_cost')]}
        records.append(dict(scene=scene,coverage=bool((d<=.04).any()),scores=scores,
            groups=[scores['P']['success'],float(not (d<=.04).any()),(1-scores['P']['success'])*scores['E']['success'],
                    (1-scores['P']['success'])*(1-scores['E']['success']) if (d<=.04).any() else 0],
            ties={k:v['indices'] for k,v in scores.items() if len(v['indices'])>1}))
        for path in [capture/'config.json',replay/'measurements.json',teacher/f'scene-{scene:03d}.json']:
            inputs.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    assert records
    for r in records:assert abs(sum(r['groups'])-1)<1e-9
    counts={k:sum(r['scores'][k]['success'] for r in records) for k in ['P','T','E']}
    paired={f'{x}-{y}':ci([r['scores'][x]['success']-r['scores'][y]['success'] for r in records],20261013 if (x,y)==('E','P') else 20261010) for x,y in [('E','P'),('T','P'),('T','E')]}
    groups={name:dict(count=float(sum(r['groups'][i] for r in records)),**ci([r['groups'][i] for r in records],20261013)) for i,name in enumerate(protocol['statistics']['groups'])}
    out=dict(complete=True,protocol_sha256=sha,scenes=len(records),trajectories=62*len(records),counts=counts,coverage=sum(r['coverage'] for r in records),groups=groups,paired=paired,
        reverse_P_success_E_failure=[r['scene'] for r in records if r['scores']['P']['success']>r['scores']['E']['success']],
        real_feature_failure_with_coverage=[r['scene'] for r in records if r['coverage'] and r['scores']['E']['success']<1],
        records=records,inputs=inputs,interpretation='Frozen new-episode confirmation. Compare against mixed62 development only; new versus old cohorts are independent, not paired.')
    (a.output/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ['records','inputs']},indent=2))


if __name__=='__main__':main()
