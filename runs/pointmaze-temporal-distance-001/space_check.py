from pathlib import Path
import argparse,csv,json
import numpy as np
p=Path(__file__).resolve().parent
def summarize():
    gate=json.loads((p/'space_gate.json').read_text(encoding='utf-8-sig'))
    scenes=json.loads((p/'scenes.json').read_text())
    rows=[]
    for s in scenes:
        sid=s['scene']
        with np.load(p/'actions'/f'{sid:03d}.npz') as a,np.load(p/'replays'/f'{sid:03d}.npz') as phys:
            goal=a['goal'];grid=phys['bfs'];e=np.load(p/'replays'/f'{sid:03d}.npy')
            assert a['P'].shape==e.shape==(62,192) and grid.shape==(62,)
            for k,feat in [('P',a['P']),('E',e)]:
                score=np.square(feat.astype('float64')-goal).sum(-1)
                assert np.isfinite(score).all()
                w=int(score.argmin())
                rows.append(dict(scene=sid,layer=s['stratum'],mode=k,chosen=w,best=int(grid.min()),selected=int(grid[w]),regret=int(grid[w]-grid.min()),progress=int(grid[w]<s['bfs'])))
    with (p/'baseline-scenes.csv').open('x',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
    result={}
    for layer in ('open','blocked','initial_success'):
        result[layer]={}
        for mode in ('P','E'):
            sample=[r for r in rows if r['layer']==layer and r['mode']==mode]
            result[layer][mode]=dict(n=len(sample),regret=float(np.mean([r['regret'] for r in sample])),progress=sum(r['progress'] for r in sample),mean_choice=sum(r['chosen']==60 for r in sample))
    b=result['blocked']['E']
    result['stop']=b['n']<gate['minimum_blocked_scenes'] or b['regret']<=gate['stop_if_mean_regret_lte_cells']
    (p/'baseline.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':summarize()
