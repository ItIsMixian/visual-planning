"""Frozen-feature L2/cosine diagnostic; normalized L2 is the same ordering as cosine."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def metric_costs(features,goal):
    f,g=np.asarray(features,dtype=np.float64),np.asarray(goal,dtype=np.float64)
    nf,ng=np.linalg.norm(f,axis=-1),np.linalg.norm(g,axis=-1)
    if not np.isfinite(f).all() or not np.isfinite(g).all() or np.any(nf<=1e-12) or np.any(ng<=1e-12):
        raise ValueError('Nonfinite or zero-norm feature')
    cosine=1-(f*g).sum(-1)/(nf*ng)
    normalized_l2=((f/nf[...,None]-g/ng[...,None])**2).sum(-1)
    np.testing.assert_allclose(normalized_l2,2*cosine,atol=1e-12)
    return {'l2':((f-g)**2).sum(-1),'cosine':cosine}


def selection(cost,dist):
    mask=cost==np.min(cost)
    return dict(success=float((dist[mask]<=.04).mean()),regret_m=float(dist[mask].mean()-dist.min()),indices=np.flatnonzero(mask).tolist())


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    allscenes=[];hashes=[]
    for folder in sorted(a.input.glob('batch-*')):
        if not folder.is_dir():continue
        cfg=json.loads((folder/'config.json').read_text()); names=cfg['candidates']; ids=cfg['scene_ids']
        rows=json.loads((folder/'measurements.json').read_text());lookup={(r['scene'],r['candidate'],r['step']):r for r in rows}
        fp=folder/'predicted_features.npz';hashes.append([str(fp.relative_to(a.input)),hashlib.sha256(fp.read_bytes()).hexdigest()])
        with np.load(fp,allow_pickle=False) as z: pred=z['predicted'];goal=z['goal']
        actual=[]
        for name in names:
            f=folder/f'{name}_actual.npz';hashes.append([str(f.relative_to(a.input)),hashlib.sha256(f.read_bytes()).hexdigest()])
            with np.load(f,allow_pickle=False) as z:actual.append(z['features'])
        actual=np.stack(actual,axis=1)
        pc=metric_costs(pred,goal[:,None,None]);ac=metric_costs(actual,goal[:,None,None])
        for j,i in enumerate(ids):
            for h,step in enumerate([5,10,15,20,25]):
                distance=np.array([lookup[i,c,step]['actual_distance_m'] for c in names])
                for label,computed,key in [('predicted',pc,'predicted_goal_cost'),('realized',ac,'actual_goal_cost')]:
                    np.testing.assert_allclose(computed['l2'][j,:,h],[lookup[i,c,step][key] for c in names],rtol=1e-5,atol=1e-4)
                for group in ['without_expert','with_expert']:
                    keep=np.array([k for k,c in enumerate(names) if group=='with_expert' or c!='expert'])
                    record=dict(scene=i,step=step,group=group,candidates=[names[k] for k in keep])
                    for label,cost in [('predicted',pc),('realized',ac)]:
                        for metric,value in cost.items():record[f'{label}_{metric}']=selection(value[j,keep,h],distance[keep])
                    allscenes.append(record)
    assert len(allscenes)==193*5*2
    summary={}
    for group in ['without_expert','with_expert']:
        summary[group]={}
        for step in [5,10,15,20,25]:
            rr=[r for r in allscenes if r['group']==group and r['step']==step];agg={}
            for label in ['predicted','realized']:
                for metric in ['l2','cosine']:
                    k=f'{label}_{metric}';agg[k]=dict(successes=sum(r[k]['success'] for r in rr),mean_regret_m=float(np.mean([r[k]['regret_m'] for r in rr])))
                d=np.array([r[f'{label}_cosine']['success']-r[f'{label}_l2']['success'] for r in rr]);rng=np.random.default_rng(20261013)
                boot=d[rng.integers(0,193,(10000,193))].mean(1)
                agg[f'{label}_cosine_minus_l2']=dict(delta=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                    gained=[r['scene'] for r,v in zip(rr,d) if v>0],lost=[r['scene'] for r,v in zip(rr,d) if v<0])
            summary[group][str(step)]=agg
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'metrics.json').write_text(json.dumps(dict(complete=True,scope='Exploratory, no learned metric; normalized L2 equals 2*cosine distance',summary=summary,scenes=allscenes,hashes=hashes),indent=2))
    print(json.dumps({g:s['25'] for g,s in summary.items()},indent=2))


if __name__=='__main__':main()
