"""Available-data sensitivity checks for the paper protocol discrepancy.

Checkpoint-stop is a coarse5-step observation rule, NOT exact micro-step stop.
Random64 subsets only test start-count sensitivity within our filtered cohort.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from visual_planning.candidate_diagnostics import compare_candidate_costs
from compare_cube_paper_metrics import aggregate


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--cohort',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();assert not args.output.exists()
    cohort=json.loads(args.cohort.read_text());lookup={r['scene']:r for r in cohort['scenes']}
    records=[];inputs=[]
    for f in sorted(args.run.glob('scene-*/replay-*/measurements.json')):
        raw=f.read_bytes();rows=json.loads(raw);by={}
        for r in rows:by.setdefault(r['candidate'],[]).append(r)
        assert len(by)==300
        original=[];stopped=[]
        for name in sorted(by):
            seq=sorted(by[name],key=lambda r:r['step']);assert [r['step'] for r in seq]==[5,10,15,20,25]
            original.append(seq[-1]);stopped.append(next((r for r in seq if r['actual_distance_m']<=.04),seq[-1]))
        def corr(rr):
            e=np.array([r['actual_goal_cost'] for r in rr]);d=np.array([r['actual_distance_m'] for r in rr])
            return compare_candidate_costs(e,e,d)['realized_vs_physical_spearman']
        a,b=corr(original),corr(stopped);i=rows[0]['scene']
        records.append({'scene':i,'initial_distance_m':lookup[i]['initial_goal_distance_m'],'fixed_rho':a,'checkpoint_stop_rho':b,
                        'zero_filled_difference':(b or 0)-(a or 0),'changed_candidates':sum(r['step']<25 for r in stopped)})
        inputs.append({'path':str(f.relative_to(args.run)),'sha256':hashlib.sha256(raw).hexdigest()})
    assert len(records)==193
    values=np.array([r['fixed_rho'] or 0 for r in records]);rng=np.random.default_rng(20261011)
    means=np.array([values[rng.choice(193,64,replace=False)].mean() for _ in range(10000)])
    out={'complete':True,'scope':__doc__,'records':records,'input_hashes':inputs,
         'summary':aggregate([{k:v for k,v in r.items() if k not in ('scene','initial_distance_m')} for r in records]),
         'fixed_zero_filled_mean':float(values.mean()),'checkpoint_stop_zero_filled_mean':float(np.mean([r['checkpoint_stop_rho'] or 0 for r in records])),
         'random64':{'seed':20261011,'draws':10000,'central95':np.quantile(means,[.025,.975]).tolist(),'minimum':float(means.min()),'fraction_at_or_below_paper033':float((means<=.033).mean()),'not_a_p_value':True},
         'omitted107_sensitivity':{'if_all_have_zero_rho':float(values.sum()/300),'required_mean_to_make_full300_equal033':float((300*.033-values.sum())/107),'hypothetical_not_measured':True},
         'cohort_sha256':hashlib.sha256(args.cohort.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.mkdir(parents=True);(args.output/'metrics.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:out[k] for k in ['fixed_zero_filled_mean','checkpoint_stop_zero_filled_mean','random64','omitted107_sensitivity']}))


if __name__=='__main__':main()
