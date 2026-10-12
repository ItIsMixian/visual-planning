"""Scene-paired comparison of mixed62 and final300 decision-local diagnostics.

The banks have different candidates. Equal-size subsets control candidate count,
not candidate distribution, CEM search history, or the presence of zero/mean plans.
"""
import argparse
import hashlib
import json
from pathlib import Path

from compare_cube_paper_metrics import aggregate


def compare(reference, final):
    assert reference['complete'] and final['complete']
    assert reference['bank_mode']=='mixed' and final['bank_mode']=='final'
    assert reference['threshold_m']==final['threshold_m']==.04
    for key in ('goal_offset','prefix_steps','shortlists','tie_policy'):
        assert reference['protocol'][key]==final['protocol'][key],key
    a={r['scene']:r for r in reference['scenes']}
    b={r['scene']:r for r in final['scenes']}
    assert len(a)==len(reference['scenes']) and len(b)==len(final['scenes'])
    assert a.keys()==b.keys()
    keys=('coverage','p_success','e_success','p_regret_m','e_regret_m',
          'predicted_vs_realized_spearman','predicted_vs_physical_spearman',
          'realized_vs_physical_spearman','selected_minus_uniform_score_error',
          'physical_range_m','physical_unique_mm','p_top30_distance_m','e_top30_distance_m')
    comparisons={}
    def paired(left,right):
        # Per-metric complete pairs; undefined values are never imputed as zero.
        return {k:right[k]-left[k] if left[k] is not None and right[k] is not None else None
                for k in keys}
    for h in reference['protocol']['prefix_steps']:
        pairs=[paired(a[i]['horizons'][str(h)]['full'],b[i]['horizons'][str(h)]['full']) for i in sorted(a)]
        comparisons[str(h)]=aggregate(pairs)
    assert final['protocol']['subset_size']==62 and final['protocol']['subset_repeats']>0
    size_pairs=[paired(a[i]['horizons']['25']['full'],b[i]['subset_repeat_mean']) for i in sorted(a)]
    transitions={}
    for i in a:
        key=a[i]['group']+' -> '+b[i]['group']
        transitions.setdefault(key,[]).append(i)
    return {'n':len(a),'final300_minus_mixed62':comparisons,
            'final_random62_mean_minus_mixed62':aggregate(size_pairs),
            'endpoint_group_transitions':transitions,
            'interpretation':'Paired exploratory comparison. Candidate count and distribution both change in full contrast; random62 fixes count only. Subset means are averaged within scene before bootstrap.'}


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--final',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():raise ValueError('Output must be fresh')
    raw=[p.read_bytes() for p in (args.reference,args.final)]
    result=compare(*(json.loads(x) for x in raw))
    result.update(complete=True,input_hashes={str(p):hashlib.sha256(x).hexdigest()
        for p,x in zip((args.reference,args.final),raw)},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.mkdir(parents=True)
    (args.output/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'n':result['n'],'endpoint':result['final300_minus_mixed62']['25']}))


if __name__=='__main__':main()
