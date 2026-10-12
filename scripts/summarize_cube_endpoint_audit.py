"""Compare E scores at exact first-success versus fixed25-step endpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from compare_cube_paper_metrics import aggregate
from visual_planning.candidate_diagnostics import compare_candidate_costs


def score(rows):
    e=np.array([r['actual_goal_cost'] for r in rows]);d=np.array([r['actual_distance_m'] for r in rows])
    rho=compare_candidate_costs(e,e,d)['realized_vs_physical_spearman']
    idx=e==e.min()
    return {'rho':rho,'rho_zero_filled':rho or 0,'physical_range_m':float(np.ptp(d)),
            'physical_std_m':float(d.std()),'physical_unique':len(np.unique(d)),
            'success_fraction':float((d<=.04).mean()),'all_success':bool((d<=.04).all()),
            'coverage':bool((d<=.04).any()),'selected_success':float((d[idx]<=.04).mean()),
            'top30_normalized_distance':float(np.mean(d[np.argsort(e,kind='stable')[:30]])/.04)}


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['run','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    args=ap.parse_args();assert not args.output.exists()
    protocol=json.loads(args.protocol.read_text());records=[];inputs=[]
    for s in protocol['scenes']:
        folder=args.run/f"scene-{s['scene']:03d}"
        validation=folder/'paired_validation.json'
        if not validation.exists():validation=folder/'verified.json'
        v=json.loads(validation.read_text());assert v['passed']
        oldpath=folder/'replay/measurements.json';newpath=folder/'replay/first_success_measurements.json'
        old=sorted([r for r in json.loads(oldpath.read_text()) if r['step']==25],key=lambda r:r['candidate'])
        new=sorted(json.loads(newpath.read_text()),key=lambda r:r['candidate'])
        assert [r['candidate'] for r in old]==[r['candidate'] for r in new]==[f'final_{i:03d}' for i in s['indices']]
        a,b=score(old),score(new)
        records.append({'scene':s['scene'],'fixed':a,'first_success':b,
                        'changed_candidates':sum(r['stopping_step']<25 for r in new),
                        'all_candidates_changed':all(r['stopping_step']<25 for r in new),
                        'stop_minus_fixed':{k:b[k]-a[k] if a[k] is not None and b[k] is not None else None for k in a}})
        for p in [oldpath,newpath,validation]:inputs.append({'path':str(p.relative_to(args.run)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    assert len(records)==64
    out={'complete':True,'scope':'64 randomly chosen starts from the existing filtered193,62 uniform frozen final-round candidates each. Exact first step1..25 satisfying physical distance<=4cm, otherwise25. Both image and physical score use same endpoint. Not the unknown author checkpoint/cohort/stop implementation.',
         'summary':{key:aggregate([r[key] for r in records]) for key in ['fixed','first_success','stop_minus_fixed']},
         'changed_candidates':sum(r['changed_candidates'] for r in records),'all_candidates_changed_scenes':sum(r['all_candidates_changed'] for r in records),
         'first_success_subgroups':{group:aggregate([r['first_success'] for r in records if r['first_success']['all_success']==(group=='all_candidates_success')]) for group in ['all_candidates_success','not_all_success']},
         'scenes':records,'input_hashes':inputs,'protocol_sha256':hashlib.sha256(args.protocol.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.mkdir(parents=True);(args.output/'metrics.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(out['summary']))


if __name__=='__main__':main()
