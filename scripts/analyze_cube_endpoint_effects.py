"""Endpoint distances for frozen choices; no outcome-dependent selection."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from cube_token_region_scores import patch_weights


def measure(cost,dist,labels):
    chosen=cost==cost.min()
    return float(dist[chosen].mean()),float(labels[chosen].mean())


def main():
    ap=argparse.ArgumentParser(__doc__)
    for name in ['prior','protocol','output']:ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();c=json.loads(a.protocol.read_text());a.output.mkdir(exist_ok=False,parents=True);results={};hashes={}
    for cohort,phase,n in [('dev','fit',193),('other','transfer',351)]:
        banks={}
        for method in c['methods']:
            if method in ['baseline','fixed_second']:continue
            suffix='predictions' if method in ['residual','nonlinear','channel'] else 'utilities' if method=='decision' else 'choices'
            f=a.prior/f'{method}-{phase}-001'/f'goal64-{suffix}.npz'
            with np.load(f) as z:banks[method]={int(sid):{k:z[k][i].copy() for k in z.files if k!='scene'} for i,sid in enumerate(z['scene'])}
            hashes[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
        rows=[]
        for folder in sorted((a.prior/'cost-maps'/(cohort+'_P')).glob('scene-*')):
            m=json.loads((folder/'result.json').read_text());sid=m['scene']
            with np.load(folder/'cost-map.npz') as z:
                full=z['cost_map'].mean((1,2));dist=z['distance_m'].copy();labels=z['success'].copy();assert np.isfinite(dist).all()
                if m['region']['eligible']:
                    w=patch_weights(m['region']['goal_box']);head=(z['cost_map']*w).sum((1,2))/w.sum();scale=max(float(head.std()),float(full.std()),1.)
                else:scale=1.
            costs={'baseline':full}
            for method in ['residual','nonlinear','channel']:costs[method]=full+(64/224)**2*banks[method][sid]['normalized_residual']*scale
            costs['decision']=-banks['decision'][sid]['utilities']
            for method in ['top2','top2-lowdim','fixed_second']:
                v=banks['top2-lowdim' if method=='fixed_second' else method][sid]
                if v['allowed'] and (method=='fixed_second' or v['logits']>0):
                    cost=np.ones(62);cost[int(v['pairs'][1])]=0;costs[method]=cost
                else:costs[method]=full
            rows.append(dict(scene=sid,values={k:measure(v,dist,labels) for k,v in costs.items()}))
        assert len(rows)==n;ix=np.random.default_rng(20261028).integers(0,n,(10000,n));b=np.array([r['values']['baseline'] for r in rows]);summary={}
        for method in c['methods']:
            v=np.array([r['values'][method] for r in rows]);delta=v[:,0]-b[:,0];rescue=v[:,1]>b[:,1];damage=v[:,1]<b[:,1]
            summary[method]=dict(success_sum=float(v[:,1].sum()),mean_m=float(v[:,0].mean()),median_m=float(np.median(v[:,0])),p90_m=float(np.quantile(v[:,0],.9)),mean_delta_m=float(delta.mean()),delta_ci95_m=np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),rescued=int(rescue.sum()),damaged=int(damage.sum()),rescue_mean_delta_m=float(delta[rescue].mean()) if rescue.any() else None,damage_mean_delta_m=float(delta[damage].mean()) if damage.any() else None)
        results[cohort]=dict(summary=summary,rows=rows)
    (a.output/'result.json').write_text(json.dumps(dict(completed=True,protocol=c,protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),inputs=hashes,results=results),indent=2));print(json.dumps({co:r['summary'] for co,r in results.items()},indent=2))


if __name__=='__main__':main()
