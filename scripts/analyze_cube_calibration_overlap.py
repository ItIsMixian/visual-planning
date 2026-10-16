"""Descriptive overlaps and pre-specified native-margin strata; no policy fitting."""
import argparse,json,hashlib,datetime
from pathlib import Path
import numpy as np


def margin(cost):
    ordered=np.sort(cost)
    return float((ordered[1]-ordered[0])/max(float(np.std(cost)),1.))


def overlap(sets,names):return [[len(sets[a]&sets[b]) for b in names] for a in names]


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['run','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();c=json.loads(a.protocol.read_text());a.output.mkdir(exist_ok=False,parents=True);names=c['methods'];results={};hashes={}
    oracle=json.loads((a.run/'oracle-costs-001/result.json').read_text())['cohorts']
    for cohort,n in [('dev',193),('other',351)]:
        scene_ids=[];base=[];margins=[]
        for f in sorted((a.run/'cost-maps'/(cohort+'_P')).glob('scene-*')):
            sid=int(f.name.split('-')[1]);scene_ids.append(sid)
            with np.load(f/'cost-map.npz') as z:
                cost=z['cost_map'].mean((1,2));base.append(float(z['success'][cost==cost.min()].mean()));margins.append(margin(cost))
        assert len(base)==n;base=np.array(base)
        if cohort=='dev':
            cuts=np.quantile(margins,[.25,.5,.75]);(a.output/'frozen-margin-bins.json').write_text(json.dumps({'cuts':cuts.tolist(),'source':'development prediction-only native fullcost','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2))
        values={}
        for method in names:
            suffix='fit' if cohort=='dev' else 'transfer';version='002' if method=='fullmap' else '001';f=a.run/f'{method}-{suffix}-{version}'/('goal64-utilities.npz' if method=='decision' else 'goal64-predictions.npz');hashes[str(f.relative_to(a.run))]=hashlib.sha256(f.read_bytes()).hexdigest()
            if method=='decision':
                with np.load(f) as z:assert np.array_equal(z['scene'],scene_ids);values[method]=z['success'].copy()
            else:
                r=json.loads((f.parent/'result.json').read_text())['heads']['goal64'];r=r['nested_oof'] if cohort=='dev' else r
                assert [row['scene'] for row in r['rows']]==scene_ids;values[method]=np.array([row['full_success'] for row in r['rows']])
        rescues={k:{sid for sid,v,b in zip(scene_ids,values[k],base) if v>b} for k in names};damages={k:{sid for sid,v,b in zip(scene_ids,values[k],base) if v<b} for k in names}
        orows=oracle[cohort]['rows'];orescue={r['scene'] for r in orows if r['outcomes']['true_goal']>r['outcomes']['P']}
        strata=[];bin_ids=np.searchsorted(cuts,margins,side='right')
        for b in range(4):
            indices=np.flatnonzero(bin_ids==b);diff=values['decision'][indices]-base[indices]
            strata.append({'bin':b,'n':len(indices),'baseline':float(base[indices].sum()),'rescued':float(np.maximum(diff,0).sum()),'damaged':float(np.maximum(-diff,0).sum())})
        results[cohort]={'names':names,'rescue_counts':{k:len(v) for k,v in rescues.items()},'damage_counts':{k:len(v) for k,v in damages.items()},'rescue_intersections':overlap(rescues,names),'damage_intersections':overlap(damages,names),'union_rescues':len(set.union(*rescues.values())),'union_damages':len(set.union(*damages.values())),'privileged_rescues':len(orescue),'overlap_privileged_rescues':{k:len(v&orescue) for k,v in rescues.items()},'decision_margin_strata':strata,'rescue_ids':{k:sorted(v) for k,v in rescues.items()},'damage_ids':{k:sorted(v) for k,v in damages.items()}}
    out={'completed':True,'protocol':c,'protocol_sha256':hashlib.sha256(a.protocol.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_prediction_hashes':hashes,'margin_cuts':cuts.tolist(),'results':results};(a.output/'result.json').write_text(json.dumps(out,indent=2));print(json.dumps({co:{k:v for k,v in r.items() if not k.endswith('_ids')} for co,r in results.items()},indent=2))


if __name__=='__main__':main()
