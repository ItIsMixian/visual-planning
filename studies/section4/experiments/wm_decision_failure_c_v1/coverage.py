import sys,numpy as np,csv
from pathlib import Path
from collections import defaultdict
g=Path(sys.argv[1])
d=defaultdict(list)
for row in csv.DictReader(open(g/'candidate_scores_v2/confirmation/per_candidate_metrics.csv')): d[row['parent_key']].append(row)
assert len(d)==20
for natural in [False,True]:
    for y in ['ever_success','fixed25_success']:
        out=[]
        for k,rows in d.items():
            assert [int(r['candidate_index']) for r in rows]==list(range(320))
            obs=np.load(g/'candidate_replay_v3/confirmation'/(k+'.npz'))
            ok=np.array([r[y]=='True' for r in rows])
            assert np.array_equal(obs[y],ok)
            ix=np.array([not natural or r['source']=='natural_cem_final_round' for r in rows])
            assert ix.sum()==(300 if natural else 320)
            z=[ok[ix].any()]
            for name in ['E1','E2','E3','E4','E5_pred','E6']:
                c=np.array([float(r[name]) for r in rows])[ix]
                assert np.isfinite(c).all()
                hit=ok[ix][c==c.min()]
                z.extend([hit[0],len(hit)>1,hit.max()!=hit.min(),hit.mean()])
            out.append(z)
        print('cov',natural,y,np.round(np.sum(out,0),3).tolist())

