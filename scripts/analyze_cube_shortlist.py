"""Exact tie-aware shortlist coverage, not deployable planning success."""
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
from cube_token_region_scores import patch_weights


def any_success(total,success,k):
    return 1-math.comb(total-success,k)/math.comb(total,k) if k<=total-success else 1.


def topk(cost,labels,k):
    cutoff=np.sort(cost)[k-1];strict=cost<cutoff
    if labels[strict].any():return 1.
    tied=cost==cutoff
    return any_success(int(tied.sum()),int(labels[tied].sum()),k-int(strict.sum()))


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['run','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();config=json.loads(a.protocol.read_text());a.output.mkdir(exist_ok=False,parents=True);results={};input_hashes={}
    for cohort,mode,n in [('dev','fit',193),('other','transfer',351)]:
        fp=a.run/f'decision-{mode}-001/goal64-utilities.npz'
        with np.load(fp) as z:utilities=dict(zip(z['scene'].tolist(),z['utilities'].copy()))
        input_hashes[str(fp.relative_to(a.run))]=hashlib.sha256(fp.read_bytes()).hexdigest();rows=[]
        for folder in sorted((a.run/'cost-maps'/(cohort+'_P')).glob('scene-*')):
            meta=json.loads((folder/'result.json').read_text());sid=meta['scene'];costs={}
            for kind in ['P','E']:
                f=a.run/'cost-maps'/(cohort+'_'+kind)/folder.name/'cost-map.npz';input_hashes[str(f.relative_to(a.run))]=hashlib.sha256(f.read_bytes()).hexdigest()
                with np.load(f) as z:
                    labels=z['success'].copy();maps=z['cost_map'];costs[kind+'_full']=z['original'].copy()
                    if meta['region']['eligible']:
                        w=patch_weights(meta['region']['goal_box']);costs[kind+'_goal']=(maps*w).sum((1,2))/w.sum()
                    else:costs[kind+'_goal']=costs[kind+'_full']
            costs['decision_goal']=-utilities[sid]
            curves={method:[topk(costs[method],labels,k) for k in config['k']] for method in config['methods']};curves['random']=[any_success(62,int(labels.sum()),k) for k in config['k']]
            rows.append(dict(scene=sid,covered=bool(labels.any()),curves=curves))
        assert len(rows)==n;mat={method:np.array([r['curves'][method] for r in rows]) for method in rows[0]['curves']};ix=np.random.default_rng(20261025).integers(0,n,(10000,n));delta=mat['decision_goal']-mat['P_full']
        results[cohort]={'n':n,'covered':sum(r['covered'] for r in rows),'success_sum':{method:v.sum(0).tolist() for method,v in mat.items()},'decision_minus_P_pp':(delta.mean(0)*100).tolist(),'decision_minus_P_ci95_pp':(np.quantile(delta[ix].mean(1),[.025,.975],axis=0)*100).tolist(),'rows':rows}
        for v in mat.values():assert np.all(np.diff(v,axis=1)>=-1e-12) and np.isclose(v[:,-1].sum(),results[cohort]['covered'])
    out=dict(completed=True,protocol=config,protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),inputs=input_hashes,results=results);(a.output/'result.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:{a:b for a,b in v.items() if a!='rows'} for k,v in results.items()},indent=2))


if __name__=='__main__':main()
