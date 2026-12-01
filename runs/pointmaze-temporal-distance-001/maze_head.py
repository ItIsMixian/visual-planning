"""CPU evaluation and fit use only image features, contiguous frame order and boundaries."""
import argparse,json,os,hashlib,time
from pathlib import Path
import numpy as np
import torch
from model_bank import image_tensor,load_model,root,read,save

def settings():return read('head-settings.json')
def encode(data):
    import h5py
    from launch_bank import verify
    assert read('baseline.json')['stop'] is False
    assert torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name()
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    parity=verify('cuda')
    model=load_model('cuda');start=time.monotonic()
    with h5py.File(data) as f,torch.inference_mode():
        px=f['pixels'];assert px.shape==(990337,96,96,3)
        offsets,lengths=np.unique(f['ep_offset'][:],return_counts=True)
        assert len(lengths)==4472 and np.array_equal(f['ep_len'][offsets],lengths)
        part=root/'features.partial.npy'
        cache=np.lib.format.open_memmap(part,mode='w+',dtype='float32',shape=(len(px),192))
        for lo in range(0,len(px),128):
            z=model.encode({'pixels':image_tensor(px[lo:lo+128],'cuda')[:,None]})['emb'][:,-1].cpu().numpy()
            assert np.isfinite(z).all()
            cache[lo:lo+len(z)]=z
        cache.flush();del cache
        part.rename(root/'features.npy')
        np.savez(root/'episodes.npz',offsets=offsets,lengths=lengths)
    save('encode-complete.json',dict(frames=990337,seconds=time.monotonic()-start,job=os.getenv('SLURM_JOB_ID'),parity=parity))
def train_and_test():
    from train_temporal_distance_head import fit
    torch.set_num_threads(4);cfg=settings()
    assert read('baseline.json')['stop'] is False
    assert read('encode-complete.json')['frames']==990337 and not torch.cuda.is_available()
    with np.load(root/'episodes.npz') as e:offsets,lengths=e['offsets'],e['lengths']
    rng=np.random.default_rng(cfg['seed']);ids=rng.permutation(len(lengths))
    n=int(len(ids)*cfg['train_fraction']);train=np.sort(ids[:n]);val=np.sort(ids[n:]);assert not np.intersect1d(train,val).size
    cache=np.load(root/'features.npy',mmap_mode='r')
    x=torch.from_numpy(np.concatenate([cache[offsets[i]:offsets[i]+lengths[i]] for i in train]))
    ranges=list(zip(np.r_[0,np.cumsum(lengths[train])[:-1]],lengths[train]))
    v=np.repeat(val[lengths[val]>=51],2);k=rng.permutation(np.arange(len(v))%11)
    a=offsets[v]+(rng.random(len(v))*(lengths[v]-5*k)).astype(int);b=a+5*k
    assert np.all(b<offsets[v]+lengths[v])
    np.savez(root/'head-split.npz',train=train,val=val,a=a,b=b)
    va,vb=torch.from_numpy(cache[a]),torch.from_numpy(cache[b])
    heads={};metrics={}
    for key in ('temporal','shuffled'):
        def checkpoint(model,step):
            with torch.no_grad():err=model(va,vb).numpy()-(b-a)
            row=dict(step=step,n=len(k),at_most_actual=float((err<=1e-6).mean()),mae=float(np.abs(err).mean()),median_excess=float(np.median(err)))
            with (root/(key+'-validation.jsonl')).open('x' if step==5000 else 'a') as f:f.write(json.dumps(row)+'\n')
            metrics[key]=row
        heads[key]=fit(x,ranges,key=='shuffled',cfg,checkpoint)
        torch.save(heads[key].state_dict(),root/(key+'.pt'))
    import csv
    rows=[]
    for s in read('scenes.json'):
        i=s['scene']
        with np.load(root/'actions'/f'{i:03d}.npz') as bank,np.load(root/'replays'/f'{i:03d}.npz') as real,torch.no_grad():
            g=torch.from_numpy(bank['goal']);bfs=real['bfs']
            for mode,features in [('P',bank['P']),('E',np.load(root/'replays'/f'{i:03d}.npy'))]:
                z=torch.from_numpy(features)
                scores={'baseline':((z.double()-g.double())**2).sum(-1)}
                scores.update({key:model(z,g) for key,model in heads.items()})
                for key,score in scores.items():
                    assert torch.isfinite(score).all();w=int(score.argmin())
                    rows.append(dict(scene=i,layer=s['stratum'],mode=mode,method=key,winner=w,regret=int(bfs[w]-bfs.min()),progress=int(bfs[w]<s['bfs'])))
    with (root/'head-scenes.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result={};base_receipt=read('baseline.json')
    for layer in ('blocked','open','initial_success'):
        result[layer]={}
        for mode in ('E','P'):
            block=result[layer][mode]={}
            grouped={m:[r for r in rows if (r['layer'],r['mode'],r['method'])==(layer,mode,m)] for m in ('baseline','temporal','shuffled')}
            n=len(grouped['baseline']);draw=np.random.default_rng(cfg['seed']).integers(0,n,(cfg['bootstrap_draws'],n))
            vec={m:np.array([r['regret'] for r in data]) for m,data in grouped.items()}
            for m,data in grouped.items():
                block[m]=dict(mean=float(vec[m].mean()),progress=sum(r['progress'] for r in data),mean_choice=sum(r['winner']==60 for r in data),n=n)
            assert block['baseline']['mean']==base_receipt[layer][mode]['regret']
            def ci(vals):return np.percentile(vals,[2.5,97.5]).tolist()
            delta=(vec['temporal']-vec['baseline'])[draw].mean(1);base=vec['baseline'][draw].mean(1)
            block['delta_ci']=ci(delta)
            block['relative_ci']=ci(delta/base) if (base>0).all() else None
            block['shuffle_minus_temporal_ci']=ci((vec['shuffled']-vec['temporal'])[draw].mean(1))
    save('heads-result.json',dict(methods=result,heldout=metrics))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['encode','fit']);ap.add_argument('--data',type=Path);a=ap.parse_args()
    if a.phase=='encode':encode(a.data)
    else:train_and_test()
