"""Independently recompute fixed-bank scores and scene-paired statistics."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from diagnose_lewm_planar import physical, write


def summarize(protocol, runs, output):
    cfg=json.loads(protocol.read_text());expected={s['scene']:s for s in cfg['scenes']}
    found={}
    for run in runs:
        identity=json.loads((run/'protocol_identity.json').read_text())
        recorded_hash=identity.get('sha256') or identity.get('protocol_sha256') or identity.get('shared_protocol_sha256')
        assert recorded_hash==hashlib.sha256(protocol.read_bytes()).hexdigest()
        for p in run.glob('scene-*/result.json'):
            r=json.loads(p.read_text())
            if not r.get('completed'):continue
            assert r['scene'] not in found,('Duplicate scene',r['scene'])
            found[r['scene']]=(p,r)
    assert set(found)==set(expected),('Missing/extra scenes',sorted(set(expected)-set(found)),sorted(set(found)-set(expected)))
    rows=[];residual=[]
    for sid in sorted(found):
        p,r=found[sid];d=p.parent
        assert r['row']==expected[sid]['row']
        actions=np.load(d/'actions.npy',allow_pickle=False)
        assert actions.shape==(62,25,2) and np.isfinite(actions).all() and abs(actions).max()<=1.000001
        assert hashlib.sha256((d/'actions.npy').read_bytes()).hexdigest()==json.loads((d/'bank.json').read_text())['sha256']
        with np.load(d/'features.npz',allow_pickle=False) as z:
            visual_e=proprio_e=None
            if r.get('model')=='cjepa':
                from scipy.optimize import linear_sum_assignment
                def cost(states,goal):
                    costs=np.empty(states.shape[:2])
                    for i in range(len(states)):
                        for t in range(states.shape[1]):
                            visual=states[i,t,:-1];target=goal[:-1]
                            _,col=linear_sum_assignment(np.square(visual[:,None]-target[None]).sum(-1))
                            costs[i,t]=np.square(visual-target[col]).mean()+np.square(states[i,t,-1]-goal[-1]).mean()
                    return costs
                scores={k:cost(z[k],z['goal']) for k in ['P','T','E']}
                proprio_e=np.square(z['E'][:,:,-1]-z['goal'][-1]).mean(-1)
                visual_e=scores['E']-proprio_e
            else:
                scores={k:np.square(z[k]-z['goal']).sum(-1) for k in ['P','T','E']}
            for k,v in scores.items():np.testing.assert_allclose(v,z[k+'_cost'],rtol=2e-4,atol=.003)
            np.testing.assert_allclose(z['P'][:,0],z['T'][:,0],rtol=0,atol=0)
            states=z['states'].copy()
            goal_state=z['goal_state'].copy()
        selected=r['selected'];rounding_ties=[]
        for k,v in scores.items():
            index=int(v[:,-1].argmin())
            if index!=selected[k]:
                np.testing.assert_allclose(v[index,-1],v[selected[k],-1],rtol=2e-6,atol=2e-6)
                rounding_ties.append(k)
        success=np.array([m[-1]['success'] for m in r['physical']],bool)
        recomputed=[physical(cfg['task'],s[-1],goal_state) for s in states]
        np.testing.assert_array_equal(success,[m['success'] for m in recomputed])
        np.testing.assert_allclose([m[-1]['physical_cost'] for m in r['physical']],
                                   [m['physical_cost'] for m in recomputed],rtol=1e-6,atol=1e-6)
        assert bool(success.any())==r['coverage']
        result={k:bool(success[i]) for k,i in selected.items()}
        assert result==r['selected_success']
        group='P_success' if result['P'] else ('no_success_candidate' if not success.any() else ('P_fail_E_success' if result['E'] else 'both_fail_with_coverage'))
        pc=np.array([m[-1]['physical_cost'] for m in r['physical']])
        item=dict(scene=sid,row=r['row'],group=group,coverage=bool(success.any()),**result,
                  reverse=result['P'] and not result['E'],selected=selected,
                  independent_rounding_ties=rounding_ties,
                  top_two_cost_gap={k:float(np.diff(np.sort(v[:,-1])[:2])[0]) for k,v in scores.items()},
                  regret={k:float(pc[i]-pc.min()) for k,i in selected.items()},
                  topk={k:{str(n):bool(success[np.argsort(v[:,-1],kind='stable')[:n]].any()) for n in [1,3,5,10]} for k,v in scores.items()})
        rows.append(item)
        if visual_e is not None:
            visual_choice=int(visual_e[:,-1].argmin());proprio_choice=int(proprio_e[:,-1].argmin())
            item['exploratory_E_components']=dict(visual_only_choice=visual_choice,proprio_only_choice=proprio_choice,
                visual_only_success=bool(success[visual_choice]),proprio_only_success=bool(success[proprio_choice]),
                original_choice_visual_cost=float(visual_e[selected['E'],-1]),
                original_choice_proprio_cost=float(proprio_e[selected['E'],-1]),
                label='Fixed-bank score-component ablation; not the original full criterion')
        if success.any() and not result['E']:
            bad=selected['E'];good=int(np.flatnonzero(success)[np.argmin(scores['E'][success,-1])])
            from scipy.stats import spearmanr
            names=[k for k in r['physical'][0][-1] if k not in ['success']]
            residual.append(dict(scene=sid,selected_failed=bad,best_scored_success=good,
                failed_errors=r['physical'][bad][-1],successful_errors=r['physical'][good][-1],
                E_cost_failed=float(scores['E'][bad,-1]),E_cost_success=float(scores['E'][good,-1]),
                ever_success_failed=any(m['success'] for m in r['physical'][bad]),
                descriptive_spearman={n:float(spearmanr(scores['E'][:,-1],[m[-1][n] for m in r['physical']]).statistic) for n in names},
                caveat='Exploratory association, not a causal decomposition of latent distance'))
    n=len(rows);rng=np.random.default_rng(42);draws=rng.integers(0,n,size=(10000,n))
    resampling_unit=cfg.get('resampling_unit','scene');weights=None
    if resampling_unit=='episode':
        from visual_planning.cluster_statistics import cluster_bootstrap_weights
        cluster_ids=[expected[r['scene']][cfg.get('cluster_key','episode')] for r in rows]
        weights=cluster_bootstrap_weights(cluster_ids)
    elif resampling_unit!='scene':raise ValueError(resampling_unit)
    def estimate(values):
        v=np.asarray(values,float);sample_means=v[draws].mean(1) if weights is None else weights@v
        return dict(count=int(v.sum()),fraction=float(v.mean()),ci95=np.quantile(sample_means,[.025,.975]).tolist())
    groups={k:estimate([r['group']==k for r in rows]) for k in ['P_success','no_success_candidate','P_fail_E_success','both_fail_with_coverage']}
    paired={a+'-'+b:estimate([int(r[a])-int(r[b]) for r in rows]) for a,b in [('E','P'),('T','P'),('T','E')]}
    topk={k:{str(t):estimate([r['topk'][k][str(t)] for r in rows]) for t in [1,3,5,10]} for k in ['P','T','E']}
    regret={k:dict(mean=float(np.mean([r['regret'][k] for r in rows])),median=float(np.median([r['regret'][k] for r in rows])),
                   p90=float(np.quantile([r['regret'][k] for r in rows],.9))) for k in ['P','T','E']}
    per_demo=[]; influence={}
    if weights is not None:
        ids=np.asarray(cluster_ids)
        for demo in sorted(set(cluster_ids)):
            rr=[r for r,c in zip(rows,cluster_ids) if c==demo]
            per_demo.append(dict(demonstration=int(demo),scenes=len(rr),
                success={k:float(np.mean([r[k] for r in rr])) for k in ['P','T','E']},
                groups={k:float(np.mean([r['group']==k for r in rr])) for k in groups},
                paired={a+'-'+b:float(np.mean([int(r[a])-int(r[b]) for r in rr])) for a,b in [('E','P'),('T','P')]}))
        for a,b in [('E','P'),('T','P')]:
            key=a+'-'+b;v=np.array([int(r[a])-int(r[b]) for r in rows])
            leave=[float(v[ids!=demo].mean()) for demo in sorted(set(cluster_ids))]
            influence[key]=dict(leave_one_demo_out_range=[min(leave),max(leave)],
                positive_demos=sum(x['paired'][key]>0 for x in per_demo),
                negative_demos=sum(x['paired'][key]<0 for x in per_demo),
                zero_demos=sum(x['paired'][key]==0 for x in per_demo),
                note='Descriptive influence audit; not an additional significance test')
    output.mkdir(parents=True,exist_ok=False)
    write(output/'result.json',dict(completed=True,task=cfg['task'],scenes=n,candidates=n*62,groups=groups,
        resampling_unit=resampling_unit,independent_clusters=len(set(cluster_ids)) if weights is not None else n,
        cluster_key=cfg.get('cluster_key','episode'),train_isolation=cfg.get('train_isolation','not documented'),
        success={k:estimate([r[k] for r in rows]) for k in ['P','T','E']},paired=paired,topk=topk,physical_regret=regret,
        reverse_cases=[r['scene'] for r in rows if r['reverse']],coverage=estimate([r['coverage'] for r in rows]),
        rows=rows,residual_cases=residual,per_demonstration=per_demo,demonstration_influence=influence,
        protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
        conclusion_boundary=cfg['train_isolation']))
    print(json.dumps(dict(task=cfg['task'],scenes=n,groups=groups,paired=paired)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--runs',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();summarize(a.protocol,a.runs,a.output)
