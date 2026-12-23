import sys,json,numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from paths import guarded_write
z=Path(__file__).resolve().parents[2]
g=Path(sys.argv[1])
rows=[]
for f in sorted(z.glob('softpair_*.npz')):
    k=f.stem[9:]
    d=np.load(f)
    x=np.load(g/'candidate_replay_v3/confirmation'/(k+'.npz'))['prefix_image']
    y=np.load(z/('soft_'+k+'.npz'))['img']
    diff=np.abs(x.astype(int)-y)
    change=diff.any(2)
    row=dict(k=k,chan=np.mean(x!=y),pixel=change.mean(),mae=diff.mean(),dmax=int(diff.max()),over1=np.mean(diff>1),over4=np.mean(diff>4),signed=float((y.astype(int)-x).mean()))
    for t,a,b in [('cpu',d['old'][:,0],d['new'][:,0]),('round',d['old'][:,1],d['new'][:,1]),('hardware',d['gpu'],d['old'][:,1]),('total',d['gpu'],d['new'][:,1])]:
        ix=np.argsort(a,kind='stable')
        iy=np.argsort(b,kind='stable')
        u,v=ix[0],iy[0]
        row[t]=dict(changed=int(u!=v),rho=float(spearmanr(a,b).statistic),top10=len(set(ix[:10])&set(iy[:10])),tie0=int(a[ix[1]]==a[u]),tie1=int(b[iy[1]]==b[v]),old=int(u),new=int(v))
        for lab in ['ever','fixed']:
            l=d[lab].astype(int)
            row[t][lab]=[int(l[u]),int(l[v]),int(l[v]>l[u]),int(l[v]<l[u])]
    rows.append(row)
print('parents',len(rows))
for key in ['chan','pixel','mae','dmax','over1','over4','signed']:
    ar=np.array([r[key] for r in rows])
    print(key,ar.min(),ar.mean(),ar.max())
for t in ['cpu','round','hardware','total']:
    arms=[r[t] for r in rows]
    print(t,'changed,tie0,tie1',*[sum(a[k] for a in arms) for k in ['changed','tie0','tie1']],'rho min/mean',min(a['rho'] for a in arms),np.mean([a['rho'] for a in arms]),'top10',np.mean([a['top10'] for a in arms]),'ever/fixed',*[np.sum([a[k] for a in arms],axis=0) for k in ['ever','fixed']])
if len(rows)==20:
    with guarded_write(z/'soft_summary.json','create').open('x') as file:json.dump(rows,file)

