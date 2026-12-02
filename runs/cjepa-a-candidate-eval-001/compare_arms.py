from pathlib import Path
import sys,subprocess,csv,json,hashlib
import numpy as np
p=Path(__file__).resolve().parent
def read_csv(f):
    with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def main():
    assert json.loads((p/'endpoint-complete.json').read_text())['status']=='success'
    for arm in ['published','A']:
        folder=p/(arm+'-split-input');folder.mkdir()
        for part in ['pilot','remaining']:
            src=p/(arm+'-'+part)
            for d in src.glob('scene-*'):(folder/d.name).symlink_to(d,target_is_directory=True)
        assert len(list(folder.glob('scene-*')))==300
        (folder/'proprio_metric.npz').symlink_to(p/(arm+'-pilot')/'proprio_metric.npz')
        subprocess.run([sys.executable,str(p/'split.py'),'--bank-dir',str(folder),'--output',str(p/(arm+'-split.json')),'--choices',str(p/(arm+'-choices.csv'))],check=True)
    expected=json.loads((p/'published.json').read_text());got=json.loads((p/'published-split.json').read_text())
    assert expected['success']==got['success']
    ref=read_csv(p/'archived-choices.csv');arms={m:{(int(r['scene']),r['criterion'],r['scorer'],r['mode']):r for r in read_csv(p/(m+'-choices.csv'))} for m in ['A','published']}
    key=lambda r:(int(r['scene']),r['criterion'],r['scorer'],r['mode'])
    for r in ref:assert r['winner']==arms['published'][key(r)]['winner']
    strata=sorted(read_csv(p/'membership.csv'),key=lambda r:int(r['scene']));assert len(strata)==300
    rows=[]
    for g,ids in [('all',list(range(300))),('block_in_place',[i for i,r in enumerate(strata) if r['group']=='都达标']),('needs_push',[i for i,r in enumerate(strata) if r['group']!='都达标'])]:
        assert len(ids)==dict(all=300,block_in_place=98,needs_push=202)[g]
        u,cluster=np.unique([strata[i]['source_demo'] for i in ids],return_inverse=True);ng=len(u)
        weights=np.random.default_rng(3072).multinomial(ng,np.full(ng,1/ng),10000);den=weights@np.bincount(cluster)
        for crit in ['official','block_only']:
            for cost in ['full','visual_only','visual+position','proprio_only'] if g=='all' else ['visual_only']:
                for mode in 'PTE':
                    a,b=[np.array([int(arms[m][i,crit,cost,mode]['success']) for i in ids]) for m in ['A','published']]
                    d=a-b;ci=np.percentile(100*(weights@np.bincount(cluster,weights=d,minlength=ng))/den,[2.5,97.5])
                    rows.append(dict(group=g,n=len(ids),clusters=ng,criterion=crit,scorer=cost,mode=mode,published=int(b.sum()),A=int(a.sum()),rescued=int((d==1).sum()),broken=int((d==-1).sum()),delta=int(d.sum()),low=ci[0],high=ci[1]))
    with (p/'paired.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (p/'evaluation-complete.json').write_text(json.dumps(dict(status='success',counts=len(rows),exploratory=True)))
if __name__=='__main__':main()
