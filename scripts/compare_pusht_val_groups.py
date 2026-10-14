"""Descriptive clean/noisy validation comparison with original-demo clusters."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from visual_planning.cluster_statistics import cluster_bootstrap_weights


def cohort(result, protocol):
    rows=result['rows'];lookup={s['scene']:s for s in protocol['scenes']}
    key=protocol.get('cluster_key','episode');ids=[lookup[r['scene']][key] for r in rows]
    assert len(set(ids))==21
    weights=cluster_bootstrap_weights(ids)
    def estimate(v):
        v=np.asarray(v,float)
        return dict(count=int(v.sum()),fraction=float(v.mean()),ci95=np.quantile(weights@v,[.025,.975]).tolist())
    groups={k:estimate([r['group']==k for r in rows]) for k in result['groups']}
    paired={a+'-'+b:estimate([int(r[a])-int(r[b]) for r in rows]) for a,b in [('E','P'),('T','P')]}
    demos=[]
    for demo in sorted(set(ids)):
        rr=[r for r,c in zip(rows,ids) if c==demo]
        demos.append(dict(demonstration=int(demo),scenes=len(rr),
            success={k:float(np.mean([r[k] for r in rr])) for k in ['P','T','E']},
            groups={k:float(np.mean([r['group']==k for r in rr])) for k in groups},
            paired={a+'-'+b:float(np.mean([int(r[a])-int(r[b]) for r in rr])) for a,b in [('E','P'),('T','P')]}))
    influence={}
    for a,b in [('E','P'),('T','P')]:
        v=np.array([int(r[a])-int(r[b]) for r in rows]);cluster=np.array(ids)
        leave=[float(v[cluster!=d].mean()) for d in sorted(set(ids))]
        influence[a+'-'+b]=dict(leave_one_demo_out_range=[min(leave),max(leave)],
            positive_demos=sum(x['paired'][a+'-'+b]>0 for x in demos),
            negative_demos=sum(x['paired'][a+'-'+b]<0 for x in demos))
    return dict(scenes=len(rows),independent_demonstrations=21,groups=groups,paired=paired,
                per_demonstration=demos,influence=influence)


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ['clean','noisy','clean-protocol','noisy-protocol','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();load=lambda p:json.loads(p.read_text())
    result=dict(clean=cohort(load(a.clean),load(a.clean_protocol)),
                noisy=cohort(load(a.noisy),load(a.noisy_protocol)),
                limits='21 independent original demonstrations, not210 independent samples. Same demo IDs but different sampled starts and trajectories. Noise scheme inferred, not author code. New frames lossless; original clean videos lossy: do not attribute every difference exclusively to noise or training familiarity.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(result,f,indent=2)


if __name__=='__main__':main()
