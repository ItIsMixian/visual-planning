from pathlib import Path
import json, csv, hashlib, platform, subprocess
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import scipy

out=Path(__file__).resolve().parent
bank=out.parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def graph(mask):
    h,w=mask.shape
    row,col=np.nonzero(mask)
    starts=[]; ends=[]; weights=[]
    for dr,dc in [(0,1),(1,0),(1,1),(1,-1)]:
        rr=row+dr;cc=col+dc
        valid=(rr>=0)&(rr<h)&(cc>=0)&(cc<w)
        r,c=row[valid],col[valid];r2,c2=rr[valid],cc[valid]
        keep=mask[r2,c2]
        if dr and dc:keep &= mask[r,c2]&mask[r2,c]
        i=r[keep]*w+c[keep];j=r2[keep]*w+c2[keep]
        starts.extend([i,j]);ends.extend([j,i])
        weights.append(np.full(2*len(i),np.hypot(dr,dc)/20))
    return coo_matrix((np.concatenate(weights),(np.concatenate(starts),np.concatenate(ends))),shape=(h*w,h*w)).tocsr()
def run():
    cfg=read(out/'config.json');res=cfg['resolution']
    assert res==20
    test=graph(np.array([[1,0],[0,1]],bool))
    assert np.isinf(dijkstra(test,indices=0)[3])
    assert np.isclose(dijkstra(graph(np.ones((2,2),bool)),indices=0)[3],np.sqrt(2)/20)
    grid=np.asarray(read(bank/'native_map.json'));h,w=grid.shape
    mask=np.repeat(np.repeat(grid!=1,res,axis=0),res,axis=1);g=graph(mask)
    def nodes(xy):
        xy=np.asarray(xy);r=np.floor((h/2-xy[...,1])*res).astype(int);c=np.floor((xy[...,0]+w/2)*res).astype(int)
        assert ((r>=0)&(r<h*res)&(c>=0)&(c<w*res)).all() and mask[r,c].all()
        return r*mask.shape[1]+c
    scenes=read(bank/'scenes.json')
    expected={(int(r['scene']),r['mode']):int(r['chosen']) for r in csv.DictReader((bank/'baseline-scenes.csv').open())}
    goals,inv=np.unique(nodes([s['goal_xy'] for s in scenes]),return_inverse=True)
    tables=dijkstra(g,indices=goals)
    costs=[];start=[];rows=[];inputs={}
    for i,s in enumerate(scenes):
        assert i==s['scene']
        paths=[bank/'actions'/f'{i:03d}.npz',bank/'replays'/f'{i:03d}.npz',bank/'replays'/f'{i:03d}.npy']
        for path in paths:inputs[str(path.relative_to(bank))]=sha(path)
        with np.load(paths[0]) as a,np.load(paths[1]) as r:
            # Equal octile path lengths may differ at machine precision across paths.
            dist=np.round(tables[inv[i],nodes(r['xy'])],12);initial=round(float(tables[inv[i],nodes(s['start_xy'])]),12)
            assert dist.shape==(62,) and np.isfinite(dist).all()
            costs.append(dist);start.append(initial)
            for mode,z in [('P',a['P']),('E',np.load(paths[2]))]:
                score=np.square(z.astype(float)-a['goal']).sum(-1);k=int(score.argmin())
                assert k==expected[i,mode]
                rows.append(dict(scene=i,layer=s['stratum'],mode=mode,chosen=k,best=int(dist.argmin()),best_distance=dist.min(),start=initial,selected=dist[k],regret=dist[k]-dist.min(),progress=int(dist[k]<initial),spread=dist.max()-dist.min(),oracle_progress=int(dist.min()<initial)))
    with (out/'baseline-scenes.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(out/'fine-distances.npz',distance=costs,start=start)
    result={}
    for layer,count in [('blocked',70),('open',125),('initial_success',5)]:
        result[layer]={}
        for mode in 'PE':
            rr=[r for r in rows if (r['layer'],r['mode'])==(layer,mode)];assert len(rr)==count
            result[layer][mode]=dict(n=count,regret=float(np.mean([r['regret'] for r in rr])),progress=sum(r['progress'] for r in rr),mean_choice=sum(r['chosen']==60 for r in rr),median_spread=float(np.median([r['spread'] for r in rr])),oracle_progress=sum(r['oracle_progress'] for r in rr))
    result['stop']=result['blocked']['E']['regret']<=cfg['stop_blocked_E_mean_regret_lte']
    (out/'baseline.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(out/'example-fields.npz',**{str(i):tables[inv[i]].reshape(mask.shape) for i in [s['scene'] for s in scenes if s['stratum']=='blocked'][:3]})
    for path in [bank/'scenes.json',bank/'native_map.json',bank/'baseline-scenes.csv',out/'config.json',Path(__file__)]:inputs[str(path.relative_to(bank))]=sha(path)
    (out/'space-receipt.json').write_text(json.dumps(dict(status='success',python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dirty=bool(subprocess.check_output(['git','status','--porcelain'])),inputs=inputs),indent=2))
    print(result)
if __name__=='__main__':run()
