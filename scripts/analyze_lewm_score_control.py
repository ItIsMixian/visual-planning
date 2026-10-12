"""Exploratory frozen-feature cosine control; primary L2 results remain unchanged."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--runs',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);rows=[];seen=set()
    for run in a.runs:
        for file in sorted(run.glob('scene-*/result.json')):
            r=json.loads(file.read_text());assert r['completed'] and r['scene'] not in seen;seen.add(r['scene'])
            with np.load(file.parent/'features.npz') as f:
                z=f['E'][:,-1].astype(np.float64);g=f['goal'].astype(np.float64)
            assert z.ndim==2 and g.ndim==1,'This control is for LeWM global latent vectors'
            norms=np.linalg.norm(z,axis=-1);gn=float(np.linalg.norm(g));assert min(norms)>0 and gn>0
            cosine=1-(z@g)/(norms*gn);chosen=int(cosine.argmin());base=r['selected']['E']
            success=np.array([x[-1]['success'] for x in r['physical']],bool)
            row=dict(scene=r['scene'],L2_choice=base,cosine_choice=chosen,L2_success=bool(success[base]),cosine_success=bool(success[chosen]),coverage=r['coverage'])
            if r['coverage'] and not success[base]:
                l2=np.square(z-g).sum(-1);good=int(np.flatnonzero(success)[np.argmin(l2[success])])
                row['residual']=dict(goal_norm=gn,failed_norm=float(norms[base]),successful_norm=float(norms[good]),
                    failed_cosine_cost=float(cosine[base]),successful_cosine_cost=float(cosine[good]),
                    failed_physical=r['physical'][base][-1],successful_physical=r['physical'][good][-1])
            rows.append(row)
    rows.sort(key=lambda x:x['scene']);n=len(rows)
    diff=np.array([int(r['cosine_success'])-int(r['L2_success']) for r in rows])
    draws=np.random.default_rng(42).integers(0,n,(10000,n))
    result=dict(completed=True,exploratory=True,scope='Same candidates, weights and real future features; only score changes. Not a replacement of the frozen primary protocol.',
        scenes=n,L2_success=sum(r['L2_success'] for r in rows),cosine_success=sum(r['cosine_success'] for r in rows),
        repaired=[r['scene'] for r in rows if not r['L2_success'] and r['cosine_success']],
        harmed=[r['scene'] for r in rows if r['L2_success'] and not r['cosine_success']],
        paired_difference=float(diff.mean()),paired_ci95=np.quantile(diff[draws].mean(1),[.025,.975]).tolist(),rows=rows)
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
