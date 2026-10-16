"""Scene-paired exploratory summaries; every predeclared condition is reported."""
import argparse, json
from pathlib import Path
import numpy as np
from cube_score_interventions import outcome


def summarize(run, config, ids):
    rows=[]
    for sid in ids:
        p=run/f'scene-{sid:03d}';m=json.loads((p/'result.json').read_text())
        assert m['completed'] and m['scene']==sid
        with np.load(p/'scores.npz',allow_pickle=False) as z:
            lab=z['success']; row={'scene':sid,'eligible':m['region']['eligible'],'coverage':bool(lab.any()),'conditions':{}}
            for v in config['variants']:
                score=z[v]; sel=np.flatnonzero(score==score.min())
                inv=None
                if lab.any() and (~lab).any():
                    delta=score[~lab,None]-score[None,lab]
                    inv=float(((delta<0)+.5*(delta==0)).mean())
                row['conditions'][v]={'success':outcome(score,lab),'selected':sel.tolist(),'inversion':inv,'selected_distance_m':float(z['distance_m'][sel].mean())}
            rows.append(row)
    outputs={}
    for subset in ('all','eligible'):
        rr=[x for x in rows if subset=='all' or x['eligible']]
        if not rr:continue
        rng=np.random.default_rng(config['statistics']['seed']);inds=rng.integers(0,len(rr),(config['statistics']['bootstrap'],len(rr)))
        base=np.array([x['conditions']['original']['success'] for x in rr]);stats={}
        for v in config['variants']:
            values=np.array([x['conditions'][v]['success'] for x in rr]);diff=values-base
            stats[v]={'success_sum':float(values.sum()),'success_rate':float(values.mean()),'rescued_equivalent':float(np.maximum(diff,0).sum()),'damaged_equivalent':float(np.maximum(-diff,0).sum()),'delta_pp':float(diff.mean()*100),'delta_ci95_pp':(np.quantile(diff[inds].mean(1),[.025,.975])*100).tolist(),'inversion_mean':float(np.mean([x['conditions'][v]['inversion'] for x in rr if x['conditions'][v]['inversion'] is not None]))}
        outputs[subset]={'scenes':len(rr),'coverage':sum(x['coverage'] for x in rr),'conditions':stats}
    return {'completed':True,'subsets':outputs,'rows':rows,'interpretation':'Exploratory; no correction for multiple conditions; not causal pose isolation or deployed P planning'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    c=json.loads(a.config.read_text());ids=c['pilot_scene_ids'] if a.pilot else c['scene_ids']
    result=summarize(a.run,c,ids)
    with a.output.open('x') as f:json.dump(result,f,indent=2)
