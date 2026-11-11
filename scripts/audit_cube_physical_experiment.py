"""Recompute fixed-candidate outcomes from downloaded GPU evidence and local references."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser(__doc__)
    for key in ['evidence','run','labels','temporal','output']:ap.add_argument('--'+key,type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists();split=json.loads((a.run/'split.json').read_text());ids=split['evaluation_scene_ids'];assert len(ids)==77
    summary=json.loads((a.evidence/'evaluation/summary.json').read_text());assert summary['completed'];arms={};ix=np.random.default_rng(20261113).integers(0,77,(10000,77))
    for arm in ['frozen','control','physical']:
        rows=json.loads((a.evidence/'evaluation'/arm/'results.json').read_text());lookup={x['scene']:x for x in rows};assert set(lookup)==set(ids)
        successes=[];distance=[];position=[];latent=[];winners=[]
        for sid in ids:
            row=lookup[sid];assert row['episode'] in split['evaluation_episode_ids'] and row['episode'] not in split['train_episode_ids']
            with np.load(a.evidence/'evaluation'/arm/f'scene-{sid:03d}.npz') as z,np.load(a.labels/f'scene-{sid:03d}/cost-map.npz') as old,np.load(a.temporal/f'scene-{sid:03d}/paired.npz') as temporal:
                assert z['scores'].shape==(62,) and np.isfinite(z['scores']).all()
                np.testing.assert_array_equal(z['success'],old['success']);np.testing.assert_array_equal(z['distance_m'],old['distance_m']);np.testing.assert_array_equal(z['xyz'],temporal['xyz'])
                k=int(np.argmin(z['scores']));assert k==row['selected'] and bool(z['success'][k])==row['success'] and float(z['distance_m'][k])==row['distance_m']
                successes.append(int(z['success'][k]));distance.append(float(z['distance_m'][k]));winners.append(k)
                pred=z['predicted_xyz'];true=z['xyz'];pred=pred-pred.mean(0,keepdims=True);true=true-true.mean(0,keepdims=True)
                position.append(np.linalg.norm(pred-true,axis=-1).mean(0));latent.append(z['latent_mse'].mean(0))
        arms[arm]={'success':np.array(successes),'distance':np.array(distance),'position':np.array(position),'latent':np.array(latent),'winners':np.array(winners)}
        assert sum(successes)==summary['arms'][arm]['successes']
    report={'passed':True,'episodes':77,'arms':{},'comparisons':{}}
    for arm,values in arms.items():report['arms'][arm]={'successes':int(values['success'].sum()),'mean_selected_distance_m':float(values['distance'].mean()),'position_difference_error_curve_m':values['position'].mean(0).tolist(),'latent_mse_curve':values['latent'].mean(0).tolist()}
    for first,second in [('physical','frozen'),('physical','control'),('control','frozen')]:
        p,b=arms[first],arms[second];delta=p['success']-b['success'];dd=p['distance']-b['distance'];entry={'rescued':int(((p['success']==1)&(b['success']==0)).sum()),'damaged':int(((p['success']==0)&(b['success']==1)).sum()),'winner_changed':int((p['winners']!=b['winners']).sum()),'success_difference':float(delta.mean()),'ci95':np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),'distance_difference_m':float(dd.mean()),'distance_ci95_m':np.quantile(dd[ix].mean(1),[.025,.975]).tolist()}
        for key in ['position','latent']:
            diff=p[key]-b[key];entry[key+'_difference_curve']=diff.mean(0).tolist();entry[key+'_difference_ci95']=np.quantile(diff[ix].mean(1),[.025,.975],axis=0).tolist()
        report['comparisons'][first+'_minus_'+second]=entry
        if first=='physical':
            saved=summary['comparisons'][first+'_minus_'+second]
            for key in ['rescued','damaged','success_difference']:assert entry[key]==saved[key]
            np.testing.assert_allclose(entry['ci95'],saved['ci95'],atol=1e-14,rtol=0)
    a.output.write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
