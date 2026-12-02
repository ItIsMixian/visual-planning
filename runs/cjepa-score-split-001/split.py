# Split C-JEPA PushT scores (P free rollout, T teacher-forced, E real replay) into visual-slot and proprio parts.
# Inputs frozen: four-cell evidence (endpoint tokens: 4 visual slots + 1 proprio token) and the linear proprio
# encoder saved by cjepa-proprio-score-control-001. Visual part = min over slot permutations of mean slot MSE
# (reproduces stored native cost to 3e-8). Proprio delta projected onto encoder columns -> position / velocity parts.
import zipfile,io,json,itertools,numpy as np
import argparse,csv
from contextlib import nullcontext
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument('--archive',type=Path,default=Path('four-cell-diagnostics-001/evidence.zip'))
ap.add_argument('--bank-dir',type=Path)
ap.add_argument('--output',type=Path,default=Path('cjepa-score-split-001/result.json'))
ap.add_argument('--choices',type=Path)
args=ap.parse_args()
z=None if args.bank_dir else zipfile.ZipFile(args.archive)
M=(np.load(args.bank_dir/'proprio_metric.npz') if args.bank_dir else np.load(io.BytesIO(z.read('runs/cjepa-proprio-score-control-001/proprio_metric.npz'))))
choices=[]
W=M['W'].astype(np.float64);D=W.shape[0];pinv=np.linalg.pinv(W);Q=W.T@W/D
perms=[list(p) for p in itertools.permutations(range(4))]
def ok(s,g,crit):
    ang=abs((s[...,4]-g[4]+np.pi)%(2*np.pi)-np.pi)
    pos=np.linalg.norm(s[...,:4]-g[:4],axis=-1) if crit=='official' else np.linalg.norm(s[...,2:4]-g[2:4],axis=-1)
    return (pos<20)&(ang<np.pi/9)
names=(sorted(args.bank_dir.glob('scene-*/features.npz')) if args.bank_dir else sorted(n for n in z.namelist() if 'cjepa-pusht-diagnostic-001' in n and n.endswith('endpoint_features.npz')))
scorers=['full','visual_only','visual+position','proprio_only']
count={(c,k,s):0 for c in ['official','block_only'] for k in 'PTE' for s in scorers}
resid={k:[] for k in 'PTE'};maxerr=0;cov={'official':0,'block_only':0};share={k:[] for k in 'PTE'}
for n in names:
    f=np.load(n if args.bank_dir else io.BytesIO(z.read(n)));g=f['goal'].astype(np.float64);st=f['states'][:,-1];gs=f['goal_state']
    succ={c:ok(st,gs,c) for c in cov}
    for c in cov: cov[c]+=succ[c].any()
    for k in 'PTE':
        e=f[k].astype(np.float64)
        if e.ndim==4:e=e[:,-1]
        vis=np.min([((e[:,:4][:,p]-g[:4][None])**2).mean((-1,-2)) for p in perms],axis=0)
        d=e[:,-1]-g[-1];prop=(d**2).mean(-1)
        maxerr=max(maxerr,np.abs(vis+prop-f[k+'_cost'][:,-1]).max())
        dl=d@pinv.T;r=d-dl@W.T
        pos=np.einsum('ni,ij,nj->n',dl[:,:2],Q[:2,:2],dl[:,:2])
        resid[k].append(((r**2).mean(-1)/np.maximum(prop,1e-12)).mean());share[k].append((prop/(vis+prop)).mean())
        sc={'full':vis+prop,'visual_only':vis,'visual+position':vis+pos,'proprio_only':prop}
        for s,v in sc.items():
            i=v.argmin()
            for c in cov:
                count[(c,k,s)]+=succ[c][i]
                choices.append(dict(scene=int(Path(n).parent.name[6:]),criterion=c,mode=k,scorer=s,winner=int(i),success=int(succ[c][i])))
    f.close()
out={'scenes':len(names),'max_reconstruction_error':float(maxerr),'coverage':{c:int(v) for c,v in cov.items()},
     'proprio_share_of_cost':{k:float(np.mean(v)) for k,v in share.items()},
     'proprio_residual_outside_encoder_span':{k:float(np.mean(v)) for k,v in resid.items()},
     'success':{c:{s:{k:int(count[(c,k,s)]) for k in 'PTE'} for s in scorers} for c in cov}}
print(json.dumps(out,indent=1,ensure_ascii=False))
with args.output.open('x' if args.choices else 'w') as dst:json.dump(out,dst,indent=1)
if args.choices:
    with args.choices.open('x',newline='') as dst:
        writer=csv.DictWriter(dst,fieldnames=list(choices[0]));writer.writeheader();writer.writerows(choices)
if z:z.close()
