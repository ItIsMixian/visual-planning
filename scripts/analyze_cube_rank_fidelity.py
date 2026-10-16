"""Exploratory scene-paired prediction/actual cost rank fidelity."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr


def paired_summary(original, regional, seed=20261016, bootstrap=10000):
    a,b=np.asarray(original,float),np.asarray(regional,float)
    if a.shape!=b.shape or a.ndim!=1:raise ValueError('Unpaired scene arrays')
    valid=np.isfinite(a)&np.isfinite(b);a,b=a[valid],b[valid]
    if not len(a):raise ValueError('No valid paired scenes')
    ix=np.random.default_rng(seed).integers(0,len(a),(bootstrap,len(a)))
    return {'paired_scenes':len(a),'undefined':int((~valid).sum()),'original_mean_rho':float(a.mean()),
            'regional_mean_rho':float(b.mean()),'delta':float((b-a).mean()),
            'delta_ci95':np.quantile((b-a)[ix].mean(1),[.025,.975]).tolist()}


def analyze(roots,ids):
    rows=[]
    for sid in ids:
        data={};ident=[]
        for model,root in roots.items():
            folder=root/f'scene-{sid:03d}';meta=json.loads((folder/'result.json').read_text())
            assert meta['completed'] and meta['scene']==sid
            ident.append((meta['row'],meta['action_sha256']))
            with np.load(folder/'scores.npz') as z:
                data[model]={v:z[v].copy() for v in ['original','token_keep_goal64']}
        if len(set(ident))!=1:raise ValueError('Scene/action identity differs')
        row={'scene':sid}
        for model in ['P','T']:
            for variant in ['original','token_keep_goal64']:
                x,y=data[model][variant],data['E'][variant]
                if x.shape!=(62,) or y.shape!=(62,) or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid62costs')
                rho=float(spearmanr(x,y).statistic)
                row[model+'_'+variant]=rho if np.isfinite(rho) else None
        rows.append(row)
    summary={model:paired_summary([x[model+'_original'] for x in rows],[x[model+'_token_keep_goal64'] for x in rows]) for model in ['P','T']}
    return {'summary':summary,'rows':rows}


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    for k in ['e','p','t','config','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();ids=json.loads(a.config.read_text())['scene_ids'];result=analyze({'E':a.e,'P':a.p,'T':a.t},ids)
    with a.output.open('x') as f:json.dump(result,f,indent=2)
