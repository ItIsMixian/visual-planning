"""Compare old and v2 results using aligned scenes and paired resampling."""
import argparse,json
from pathlib import Path
import numpy as np

GROUPS=('P_success','no_success_candidate','P_fail_E_success','both_fail_with_coverage')


def normalize(summary):
    rows=[]
    if 'records' in summary:
        for r in summary['records']:
            rows.append(dict(scene=r['scene'],groups=r['groups'],**{k:r['scores'][k]['success'] for k in ('P','T','E')}))
    else:
        for r in summary['rows']:
            rows.append(dict(scene=r['scene'],groups=r['group_values'],**{k:r[k] for k in ('P','T','E')}))
    assert len({r['scene'] for r in rows})==len(rows)
    for r in rows:
        assert len(r['groups'])==4 and abs(sum(r['groups'])-1)<1e-9
        assert all(0<=r[k]<=1 for k in ('P','T','E'))
    return {r['scene']:r for r in rows}


def compare(old,new):
    a,b=normalize(old),normalize(new)
    assert set(a)==set(b), 'Old/v2 scene sets must match exactly'
    ids=sorted(a);n=len(ids);result={}
    for label,values in [('old',a),('v2',b)]:
        result[label]={k:np.array([values[s][k] for s in ids],float) for k in ('P','T','E')}
        result[label].update({name:np.array([values[s]['groups'][i] for s in ids],float) for i,name in enumerate(GROUPS)})
        result[label]['E-P']=result[label]['E']-result[label]['P']
        result[label]['T-P']=result[label]['T']-result[label]['P']
    outputs={}
    for metric in result['old']:
        seed=20261010 if metric=='T-P' else 20261013
        ix=np.random.default_rng(seed).integers(0,n,(10000,n))
        def estimate(v):return dict(count=float(v.sum()),fraction=float(v.mean()),ci95=np.quantile(v[ix].mean(1),[.025,.975]).tolist())
        x,y=result['old'][metric],result['v2'][metric]
        outputs[metric]=dict(old=estimate(x),v2=estimate(y),v2_minus_old=estimate(y-x))
    return dict(completed=True,scenes=n,scene_ids=ids,metrics=outputs,
        resampling='10000 scene-paired bootstrap; same scene draw for old and v2. Candidate rows are not independent samples.',
        seeds={'T-P':20261010,'other':20261013},
        note='Common resampling for side-by-side comparison; archived summaries remain unchanged. Differences reflect the declared replay intervention, not a model retraining experiment.')


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ('old','new','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();r=compare(json.loads(a.old.read_text()),json.loads(a.new.read_text()))
    with a.output.open('x') as f:json.dump(r,f,indent=2)


if __name__=='__main__':main()
