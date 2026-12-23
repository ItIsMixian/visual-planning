from pathlib import Path
from paths import guarded_write
import numpy as np,json,csv,sys,hashlib
from scipy.ndimage import maximum_filter,minimum_filter
z=Path(__file__).resolve().parents[2]
g=Path(sys.argv[1])
ref={r['parent_key']:r for r in csv.DictReader(open(sys.argv[2]))}
assert len(ref)==20
for name,stem in [('mesa','pair'),('soft','softpair')]:
    files=sorted(z.glob(stem+'_*.npz'))
    if len(files)!=20:continue
    stats=[]
    for f in files:
        k=f.stem[len(stem)+1:]
        rec=np.load(g/'candidate_replay_v3/confirmation'/(k+'.npz'))
        d=np.load(f)
        inp=np.load(z/(name+'_'+k+'.npz'))
        x=rec['prefix_image'].astype(int)
        y=inp['img'].astype(int)
        seg=inp['seg']
        delta=np.abs(x-y)
        edge=(maximum_filter(seg,size=(3,3,1))!=minimum_filter(seg,size=(3,3,1))).any(-1)
        e=delta.sum(-1)
        match=(delta.max()==int(ref[k]['pixel_max_abs_diff']) and abs((x!=y).mean()-float(ref[k]['pixel_changed_fraction']))<1e-10)
        assert np.array_equal(rec['predicted_cost'],d['gpu'])
        idx=np.flatnonzero(rec['source'].astype(str)=='natural_cem_final_round')
        assert len(idx)==300
        row=[match,edge.mean(),e[edge].sum()/e.sum(),e[edge].mean()/3,e[~edge].mean()/3,(delta<=1).mean(),(delta==1).sum()/(delta>0).sum()]
        for subset in [np.arange(320),idx]:
            a,b=[subset[np.argmin(d[key][subset,0])] for key in ['old','new']]
            row.extend([a!=b,d['ever'][a],d['ever'][b],d['ever'][a]!=d['ever'][b],d['fixed'][a],d['fixed'][b],d['fixed'][a]!=d['fixed'][b]])
        stats.append(row)
    vals=np.asarray(stats)
    print(name,'matches',int(vals[:,0].sum()),'mean edgeFrac edgeErrorShare maeEdge maeInside within1 eq1OfChanged',vals[:,1:7].mean(0).round(6).tolist(),'mixed and natural',vals[:,7:].sum(0).astype(int).tolist())

