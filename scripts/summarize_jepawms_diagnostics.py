"""Verify JEPA-WMs score archives against their frozen physical bank and summarize."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from visual_planning.cluster_statistics import cluster_bootstrap_weights


def summarize(protocol,runs,bank,output,statistics_protocol=None,v2_bank=None):
    cfg=json.loads(protocol.read_text());expected={s['scene']:s for s in cfg['scenes'] if 'all_scene_ids' not in cfg or s['scene'] in cfg['all_scene_ids']}
    scientific=json.loads(statistics_protocol.read_text()) if statistics_protocol else cfg
    if cfg.get('task')!='pusht':
        assert statistics_protocol is not None
        assert cfg['protocol_sha256']==hashlib.sha256(statistics_protocol.read_bytes()).hexdigest()
    else:
        if statistics_protocol:
            canonical={s['scene']:s for s in scientific['scenes']}
            assert set(canonical)==set(expected),'Statistical protocol has different scene IDs'
            for sid in expected:
                for key in ['row','episode',scientific.get('cluster_key','episode')]:
                    assert expected[sid].get(key)==canonical[sid].get(key),(sid,key)
            for key in ['dataset','horizon','score_steps','history','initial_history','action_mean','action_scale','candidates','cem','sampling_seed_base','success']:
                assert cfg.get(key)==scientific.get(key),('Protocol mismatch',key)
        if scientific.get('resampling_unit') not in ['scene','episode']:
            raise ValueError('Explicit resampling_unit required; never silently infer independent scenes')
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    found={};methods=None
    for run in runs:
        identity=json.loads((run/'protocol_identity.json').read_text());assert identity['protocol_sha256']==digest(protocol)
        if v2_bank:assert identity['v2_protocol_sha256']==digest(v2_bank/'protocol.json')
        current=list(identity['scores']);methods=current if methods is None else methods;assert current==methods
        for p in run.glob('scene-*/result.json'):
            r=json.loads(p.read_text());assert r['completed'] and r['scene'] not in found
            found[r['scene']]=(p.parent,r)
    assert set(found)==set(expected),('Incomplete bank',len(found),len(expected))
    rows=[]
    for sid,(folder,r) in sorted(found.items()):
        scene=expected[sid];assert r['row']==scene['row']
        with np.load(folder/'scores.npz') as z:
            scores={k:z[k].copy() for k in methods};success=z['success'].copy()
        assert success.shape==(62,)
        if cfg.get('task')=='pusht':
            src=list(bank.glob(f'worker-*/scene-{sid:03d}'));assert len(src)==1;src=src[0]
            physical=json.loads((src/'result.json').read_text())['physical'];original=np.array([x[-1]['success'] for x in physical]);action=src/'actions.npy'
        elif v2_bank:
            src=bank/f'scene-{sid:03d}'
            captures=[p for p in src.glob('capture-*') if (p/'result.json').exists() and json.loads((p/'result.json').read_text()).get('completed')]
            assert len(captures)==1
            action=captures[0]/'candidate_actions.npy'
            matches=list(v2_bank.glob(f'worker-*/scene-{sid:03d}'));assert len(matches)==1
            meta=json.loads((matches[0]/'result.json').read_text());assert meta['completed'] and meta['action_sha256']==digest(action)
            assert sorted(x['index'] for x in meta['candidates'])==list(range(62))
            original=np.array([next(x['terminal_success'] for x in meta['candidates'] if x['index']==i) for i in range(62)])
            for i in range(62):
                with np.load(matches[0]/f'candidate-{i:03d}.npz') as z:
                    assert bool(z['success'][-1])==bool(original[i])
                    assert bool(np.linalg.norm(z['cube_pos'][-1]-z['goal_pos'])<=.04)==bool(original[i])
        else:
            src=bank/f'scene-{sid:03d}'
            pp=[p for p in src.glob('replay-*/measurements.json') if json.loads((p.parent/'result.json').read_text()).get('completed')];assert len(pp)==1
            measurements=json.loads(pp[0].read_text());end={x['candidate']:x['endpoint_success'] for x in measurements if x['step']==25};original=np.array([end[x] for x in r['candidates']]);action=pp[0].parent/'candidate_actions.npy'
        assert digest(action)==r['action_sha256'];np.testing.assert_array_equal(success,original)
        selected={k:int(v[:,-1].argmin()) for k,v in scores.items()};assert selected==r['selected']
        with np.load(folder/'selected_features.npz') as z:
            for k in methods:
                assert scores[k].shape==(62,5) and np.isfinite(scores[k]).all()
                np.testing.assert_allclose(np.square(z[k]-z['goal']).sum(),scores[k][selected[k],-1],rtol=2e-5,atol=2e-3)
        if 'T' in methods:np.testing.assert_array_equal(scores['P'][:,0],scores['T'][:,0]);assert r['first_step_P_T_equal']
        result={k:bool(success[i]) for k,i in selected.items()};assert result==r['selected_success']
        ties={k:np.flatnonzero(v[:,-1]==v[:,-1].min()).tolist() for k,v in scores.items()}
        if cfg.get('task')!='pusht':result={k:float(success[ties[k]].mean()) for k in methods}
        group='P_success' if result['P'] else ('no_success_candidate' if not success.any() else ('P_fail_E_success' if result['E'] else 'both_fail_with_coverage'))
        group_values=[float(result['P']),float(not success.any()),(1-float(result['P']))*float(result['E']),(1-float(result['P']))*(1-float(result['E'])) if success.any() else 0.]
        assert abs(sum(group_values)-1)<1e-9
        rows.append(dict(group_values=group_values,ties=ties,scene=sid,row=r['row'],group=group,coverage=bool(success.any()),**result,reverse=result['P']>result['E'],selected=selected))
    n=len(rows);clustered=scientific.get('resampling_unit')=='episode'
    ids=[expected[x['scene']][scientific.get('cluster_key','episode')] if clustered else x['scene'] for x in rows]
    weights=cluster_bootstrap_weights(ids,replicates=10000,seed=42)
    def est(v,seed=None):
        v=np.asarray(v,float)
        if clustered:samples=weights@v
        else:
            rng=np.random.default_rng(20261013 if seed is None else seed);samples=v[rng.integers(0,n,(10000,n))].mean(1)
        return dict(count=float(v.sum()),fraction=float(v.mean()),ci95=np.quantile(samples,[.025,.975]).tolist())
    groups={k:est([x['group_values'][i] for x in rows]) for i,k in enumerate(['P_success','no_success_candidate','P_fail_E_success','both_fail_with_coverage'])}
    pairs=[('E','P')]+([('T','P'),('T','E')] if 'T' in methods else [])
    paired={a+'-'+b:est([float(x[a])-float(x[b]) for x in rows],20261013 if (a,b)==('E','P') else 20261010) for a,b in pairs}
    per_demo=[]
    for demo in sorted(set(ids)):
        rr=[x for x,c in zip(rows,ids) if c==demo]
        per_demo.append(dict(demonstration=int(demo),scenes=len(rr),success={k:float(np.mean([x[k] for x in rr])) for k in methods},groups={k:float(np.mean([x['group']==k for x in rr])) for k in groups}))
    output.mkdir(parents=True,exist_ok=False)
    result=dict(completed=True,model='JEPA-WMs self-trained vanilla 2-pass',scenes=n,methods=methods,groups=groups,paired=paired,success={k:est([x[k] for x in rows]) for k in methods},coverage=est([x['coverage'] for x in rows]),reverse_cases=[x['scene'] for x in rows if x['reverse']],rows=rows,per_demonstration=per_demo,independent_clusters=len(set(ids)),resampling_unit='episode' if clustered else 'scene',protocol_sha256=digest(statistics_protocol or protocol),inference_protocol_sha256=digest(protocol),statistical_protocol_sha256=digest(statistics_protocol or protocol),verification='All score shapes/finite/rank and labels checked; selected feature costs independently recomputed. Full feature tensors for all candidates not retained.')
    if v2_bank:
        result['v2_protocol_sha256']=digest(v2_bank/'protocol.json')
        result['model']=identity.get('model',result['model'])
    (output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ['scenes','methods','groups','paired']}))

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    for k in ['protocol','bank','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--v2-bank',type=Path)
    p.add_argument('--statistics-protocol',type=Path);p.add_argument('--runs',type=Path,nargs='+',required=True);a=p.parse_args();summarize(a.protocol,a.runs,a.bank,a.output,a.statistics_protocol,a.v2_bank)
