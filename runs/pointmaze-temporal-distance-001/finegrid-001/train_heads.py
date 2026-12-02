"""Train frozen-config heads with the existing MRN fit and save portable parameters."""
from pathlib import Path
import hashlib,json,os,time
import numpy as np
import torch
from train_temporal_distance_head import fit
p=Path(__file__).resolve().parent
def run():
    assert not torch.cuda.is_available() and json.loads((p/'baseline.json').read_text())['stop'] is False
    assert json.loads((p/'encode-complete.json').read_text())['frames']==990337
    cfg=json.loads((p/'head-settings.json').read_text(encoding='utf-8-sig'))
    torch.set_num_threads(4)
    with np.load(p/'episodes.npz') as arr:offsets,lengths=arr['offsets'],arr['lengths']
    rng=np.random.default_rng(cfg['seed']);order=rng.permutation(len(lengths));n=int(len(order)*cfg['train_fraction'])
    train,val=np.sort(order[:n]),np.sort(order[n:])
    assert len(lengths)==4472 and not np.intersect1d(train,val).size
    cache=np.load(p/'features.npy',mmap_mode='r')
    x=torch.from_numpy(np.concatenate([cache[offsets[i]:offsets[i]+lengths[i]] for i in train]))
    ranges=list(zip(np.r_[0,np.cumsum(lengths[train])[:-1]],lengths[train]))
    v=np.repeat(val[lengths[val]>=51],2);k=rng.permutation(np.arange(len(v))%11)
    a=offsets[v]+(rng.random(len(v))*(lengths[v]-5*k)).astype(int);b=a+5*k
    assert np.all(b<offsets[v]+lengths[v])
    np.savez(p/'head-split.npz',train=train,val=val,a=a,b=b)
    va,vb=torch.from_numpy(cache[a]),torch.from_numpy(cache[b])
    for key in ['temporal','shuffled']:
        def checkpoint(model,step):
            with torch.no_grad(): err=model(va,vb).numpy()-(b-a)
            row=dict(step=step,n=len(k),at_most_actual=float((err<=1e-6).mean()),mae=float(np.abs(err).mean()),median_excess=float(np.median(err)))
            with (p/(key+'-validation.jsonl')).open('x' if step==5000 else 'a') as f:f.write(json.dumps(row)+'\n')
            print(key,row,flush=True)
        head=fit(x,ranges,key=='shuffled',cfg,checkpoint)
        torch.save(head.state_dict(),p/(key+'.pt'))
        with torch.inference_mode():
            scores={}
            for i in range(200):
                with np.load(p/'actions'/f'{i:03d}.npz') as arr:
                    goal=torch.from_numpy(arr['goal'])
                    for mode,feat in [('P',arr['P']),('E',np.load(p/'replays'/f'{i:03d}.npy'))]:
                        scores.setdefault(mode,[]).append(head(torch.from_numpy(feat),goal).numpy())
            np.savez_compressed(p/(key+'-scores.npz'),**scores)
    (p/'fit-complete.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],train_episodes=n,val_episodes=len(val),heldout_pairs=len(k),steps=cfg['steps'],torch=torch.__version__)))
if __name__=='__main__':run()
