"""Episode-weighted score errors over all candidates, not only selected minima."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def bootstrap_mean(values):
    v=np.asarray(values,dtype=float)
    if len(v)==0:return {'n':0,'mean':None,'ci95':None}
    rng=np.random.default_rng(20261013)
    b=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
    return dict(n=len(v),mean=float(v.mean()),ci95=np.quantile(b,[.025,.975]).tolist())


def summarize(rows):
    report={}
    for h in [5,10,15,20,25]:
        hs={}
        for source in ['nonexpert','replay','perturb','zero','expert']:
            subset=[r for r in rows if r['step']==h and
                    ((source=='nonexpert' and r['candidate']!='expert') or
                     (source=='replay' and r['candidate'].endswith('_replay')) or
                     (source=='perturb' and r['candidate'].startswith('perturb_')) or r['candidate']==source)]
            ids=sorted({r['scene'] for r in subset}); scenes=[]
            for i in ids:
                rr=[r for r in subset if r['scene']==i]
                err=np.array([r['predicted_goal_cost']-r['actual_goal_cost'] for r in rr])
                ok=np.array([r['endpoint_success'] for r in rr])
                item=dict(scene=i,mean_error=float(err.mean()),optimistic_fraction=float((err<0).mean()),
                          success_error=float(err[ok].mean()) if ok.any() else None,
                          failure_error=float(err[~ok].mean()) if (~ok).any() else None)
                if ok.any() and (~ok).any():
                    p=np.array([r['predicted_goal_cost'] for r in rr]);a=np.array([r['actual_goal_cost'] for r in rr])
                    # Fraction of good/bad pairs where the bad candidate receives a smaller cost.
                    item['predicted_bad_preferred']=float(((p[~ok,None]<p[ok][None,:])+0.5*(p[~ok,None]==p[ok][None,:])).mean())
                    item['realized_bad_preferred']=float(((a[~ok,None]<a[ok][None,:])+0.5*(a[~ok,None]==a[ok][None,:])).mean())
                    item['extra_pair_error']=item['predicted_bad_preferred']-item['realized_bad_preferred']
                scenes.append(item)
            hs[source]={k:bootstrap_mean([r[k] for r in scenes if r.get(k) is not None]) for k in
                ['mean_error','optimistic_fraction','success_error','failure_error','predicted_bad_preferred','realized_bad_preferred','extra_pair_error']}
            hs[source]['scenes']=scenes
        report[str(h)]=hs
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=[];sources=[]
    for f in sorted(a.input.glob('measurements*.json')):
        raw=f.read_bytes();rows.extend(json.loads(raw));sources.append(dict(name=f.name,sha256=hashlib.sha256(raw).hexdigest()))
    assert len(rows)==193*16*5 and len({(r['scene'],r['candidate'],r['step']) for r in rows})==len(rows)
    result=dict(scope='Exploratory; episode-weighted, pointwise CIs, no multiple-testing claim',input_hashes=sources,groups=summarize(rows))
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'bias.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({g:{k:v for k,v in value.items() if k!='scenes'} for g,value in result['groups']['25'].items()},indent=2))
