"""CPU scoring only, gated on a complete, numerically verified training-frame cache."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import traceback
from importlib.metadata import version

import h5py
import hdf5plugin
import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import v2

out = Path(os.getenv('TD_OUTPUT',Path(__file__).resolve().parent)).resolve()
source = Path(os.getenv('TD_CACHE',out)).resolve()
old = out.parent / 'pusht-temporal-distance-001'
root = old.parent.parent
seed = 3072

def read(p):
    return json.loads(p.read_text())

def save(name, obj):
    with (out / name).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20), b''):
            h.update(chunk)
    return h.hexdigest()

class MRN(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi=nn.Sequential(nn.Linear(192,128),nn.ReLU(),nn.Linear(128,64))
    def forward(self,a,b):
        u,v=(self.phi(a)-self.phi(b)).chunk(2,-1)
        return u.norm(dim=-1)+v.relu().amax(-1)

def local_batches(ranges, shuffle_time, cfg, gen):
    rng=np.random.default_rng(seed)
    shuffled_rng=np.random.default_rng(seed+9)
    local=[]
    for start,length in ranges:
        order=shuffled_rng.permutation(length) if shuffle_time else np.arange(length)
        if cfg.get('local_pairs')=='all_transitions':
            local.append(np.column_stack((start+order[:-1],start+order[1:])))
        else:
            idx=rng.integers(0,length-1,size=cfg['pairs_per_episode'])
            local.append(np.column_stack((start+order[idx],start+order[idx+1])))
    local=torch.from_numpy(np.concatenate(local))
    if cfg.get('local_pairs')=='all_transitions':
        assert len(local)==sum(length-1 for _,length in ranges)
        for _ in range(cfg['steps']):
            yield local[torch.randint(len(local),(cfg['batch_size'],),generator=gen)].T
    else:
        for _ in range(cfg['epochs']):
            for ix in torch.randperm(len(local),generator=gen).split(cfg['batch_size']):
                yield local[ix].T

def fit(x, ranges, shuffle_time, cfg, checkpoint=None):
    torch.manual_seed(seed)
    net=MRN()
    raw=nn.Parameter(torch.tensor(np.log(np.expm1(.01)),dtype=torch.float32))
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    dual=torch.optim.Adam([raw],lr=.01)
    gen=torch.Generator().manual_seed(seed+1)
    for step,(a,b) in enumerate(local_batches(ranges,shuffle_time,cfg,gen),1):
        # Independent uniform draws over all training frames, including cross-episode pairs.
        src,dst=torch.randint(len(x),(2,len(ix)),generator=gen)
        violation=(net(x[a],x[b])-1).relu().square().mean()-.25**2
        push=F.softplus(500-net(x[src],x[dst]),beta=.01).mean()
        multiplier=F.softplus(raw)
        loss=push+multiplier.detach()*violation-multiplier*violation.detach()
        assert torch.isfinite(loss)
        opt.zero_grad();dual.zero_grad();loss.backward();opt.step();dual.step()
        if checkpoint and step%cfg['checkpoint_interval']==0:
            checkpoint(net,step)
    return net.eval()

def heldout(pixels,indices):
    sys.path.insert(0,str(root/'runs/repair-release-014/scripts'))
    from cube_model_adapter import load_lewm_model
    model,_=load_lewm_model(root,lambda n,v: save('holdout-'+n,v),'pusht')
    transform=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize([.485,.456,.406],[.229,.224,.225]),v2.Resize(224)])
    features=[]
    with torch.no_grad():
        for i in range(0,len(indices),64):
            images=np.stack([pixels[int(j)] for j in indices[i:i+64]])
            inp=transform(torch.from_numpy(images).permute(0,3,1,2))
            features.append(model.encode({'pixels':inp[:,None]})['emb'][:,-1])
    return torch.cat(features)

def main():
    torch.set_num_threads(min(8,int(os.getenv('SLURM_CPUS_PER_TASK','4'))))
    assert not torch.cuda.is_available()
    assert read(source/'cuda-gate.json')['passed']
    assert read(source/'cuda-complete.json')['frames']==2063786
    split=old/'pair-indices.npz'
    assert digest(split)=='de018fbd565d823269ee5bfc543dd31dc1a2cc3e97b7e9c1447dfd4cb147fce0'
    cfg=read(old/'settings.json')
    cache_sha=digest(source/'train_features.npy')
    revised=source!=out
    if revised:
        expected_sha=read(source/'head-config.json')['train_feature_sha']
        save('cache-check.json',dict(source=str(source),expected=expected_sha,actual=cache_sha,passed=expected_sha==cache_sha))
        assert cache_sha==expected_sha,'training cache hash mismatch'
        cfg.update(read(out/'sampling.json'))
    cache=np.load(source/'train_features.npy',mmap_mode='c')
    rows=np.load(source/'train_rows.npy')
    assert cache.shape==(len(rows),192) and len(rows)==2063786 and cache.dtype==np.float32
    pairs=np.load(split); val=pairs['val'];val=val[val[:,2]<11]
    ids,inv=np.unique(val[:,:2].reshape(-1),return_inverse=True)
    with h5py.File(root/'data/lewm/pusht_expert_train.h5') as f:
        ends=np.r_[np.unique(f['ep_offset'][:]),len(f['pixels'])]
        train=np.sort(pairs['train_episode']); lengths=np.diff(ends)[train]
        expected=np.concatenate([np.arange(ends[e],ends[e+1]) for e in train])
        assert np.array_equal(expected,rows)
        assert np.isin(np.searchsorted(ends,ids,side='right')-1,pairs['val_episode']).all()
        vh=heldout(f['pixels'],ids)
    ranges=list(zip(np.r_[0,np.cumsum(lengths)[:-1]],lengths))
    val_pairs=inv.reshape(-1,2);actual=val[:,1]-val[:,0]
    assert np.array_equal(actual,5*val[:,2])
    save('head-config.json',dict(job=os.getenv('SLURM_JOB_ID'),script=digest(Path(__file__)),versions={k:version(k) for k in ('torch','numpy','scipy')},cfg=cfg,unit='environment_step',epsilon=.25,lambda_init=.01,dual_lr=.01,transform='-softplus(500-d,beta=.01)',train_feature_sha=cache_sha,split_sha=digest(split),training_episodes=len(ranges),local_pair_count=int(sum(n-1 for _,n in ranges)) if revised else len(ranges)*cfg['pairs_per_episode'],shuffle='permute frame order independently within each training episode',source='QRL official global_push.py and local_constraint.py'))
    heads={}; validation={}
    for method in ('qrl','time_shuffled'):
        def checkpoint(net,step):
            with torch.no_grad():
                y=net(vh[val_pairs[:,0]],vh[val_pairs[:,1]]).numpy()
            row=dict(step=step,n=len(actual),at_most_actual=float((y<=actual+1e-6).mean()),mae=float(abs(y-actual).mean()),median_excess=float(np.median(y-actual)))
            with (out/(method+'-heldout.jsonl')).open('x' if step==cfg['checkpoint_interval'] else 'a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
            print(method,row,flush=True)
        head=fit(torch.from_numpy(cache),ranges,method=='time_shuffled',cfg,checkpoint if revised else None)
        heads[method]=head
        torch.save(head.state_dict(),out/(method+'.pt'))
        with torch.no_grad():
            y=head(vh[val_pairs[:,0]],vh[val_pairs[:,1]]).numpy()
        validation[method]=dict(n=len(actual),at_most_actual=float((y<=actual+1e-6).mean()),median_excess=float(np.median(y-actual)),mae=float(abs(y-actual).mean()))
    if revised:
        hist=read(source/'head-results.json')['methods']['qrl']
    bank=read(old/'inputs.json');audit=list(csv.DictReader((old/'scene-audit.csv').open()))
    grouped=read(old/'development_original_episode_groups.json')['original_ids']
    _,group=np.unique(grouped,return_inverse=True);ng=group.max()+1
    draws=np.random.default_rng(seed).multinomial(ng,np.full(ng,1/ng),10000);denom=draws@np.bincount(group)
    flags={k:[] for k in ('official','block','near','physical')}
    methods={'euclidean':{},'symmetric':{},'qrl':{},'time_shuffled':{}}
    for m in ('euclidean','symmetric'):
        with np.load(old/(m+'-scores.npz')) as z:methods[m]={k:z[k] for k in 'PTE'}
    for m in heads:methods[m]={k:[] for k in 'PTE'}
    for i,(path,h) in enumerate(sorted(bank.items(),key=lambda x:int(Path(x[0]).parent.name[6:]))):
        assert digest(root/path)==h and i==int(Path(path).parent.name[6:])
        with np.load(root/path) as z, torch.no_grad():
            goal=torch.from_numpy(z['goal']);d=z['states'][:,-1]-z['goal_state'];j=np.linalg.norm(d[:,:4],axis=-1);b=np.linalg.norm(d[:,2:4],axis=-1);a=abs(np.arctan2(np.sin(d[:,4]),np.cos(d[:,4])))
            for k,v in [('official',(j<20)&(a<np.pi/9)),('block',(b<20)&(a<np.pi/9)),('near',(j<10)&(a<np.pi/18)),('physical',j/20+a/(np.pi/9))]:flags[k].append(v)
            for k in 'PTE':
                endpoint=torch.from_numpy(z[k][:,-1]);ref=(endpoint.double()-goal.double()).square().sum(-1);assert int(ref.argmin())==int(audit[i][k])==methods['euclidean'][k][i].argmin()
                for m,net in heads.items():methods[m][k].append(net(endpoint,goal).numpy())
    flags={k:np.stack(v) for k,v in flags.items()};outcomes={};base={}
    for name,scores in methods.items():
        outcomes[name]={}
        if name in heads:np.savez_compressed(out/(name+'-scores.npz'),**scores)
        for k in 'PTE':
            v=np.asarray(scores[k]);assert v.shape==(300,62) and np.isfinite(v).all()
            winners=v.argmin(-1);entry=outcomes[name][k]={}
            for label in ('official','block'):
                ok=flags[label][np.arange(300),winners]
                if name=='euclidean':base[k,label]=ok
                prior=base[k,label];diff=ok.astype(int)-prior
                ci=np.percentile(100*(draws@np.bincount(group,weights=diff,minlength=ng))/denom,[2.5,97.5])
                entry[label]=dict(success=int(ok.sum()),rescued=int((ok&~prior).sum()),broken=int((prior&~ok).sum()),delta=int(diff.sum()),ci_pp=ci.tolist())
            for label in ('official','near'):
                rho=[spearmanr(x[m],y[m]).statistic for x,y,m in zip(v,flags['physical'],flags[label]) if m.sum()>=3 and np.ptp(x[m])>0 and np.ptp(y[m])>0]
                entry[label+'_spearman']=dict(defined=len(rho),median=float(np.median(rho)) if rho else None)
            ranked=np.sort(v,axis=1);gap=ranked[:,1]-ranked[:,0]
            entry['gap_percentiles_0_10_25_50_75_90_100']=np.percentile(gap,[0,10,25,50,75,90,100]).tolist()
    if revised:
        outcomes['v2_qrl']=hist
    q=outcomes['qrl'];g1=all(q[k]['official']['delta']>=-3 and q[k]['official']['ci_pp'][0]>=-3 for k in 'PE')
    g2=q['E']['official']['delta']>=5 and q['E']['official']['ci_pp'][0]>0
    save('head-results.json',dict(methods=outcomes,expert_validation=validation,gate1=bool(g1),gate2=bool(g2)))
if __name__=='__main__':
    try:main()
    except Exception:
        (out/'head-failure.txt').write_text(traceback.format_exc())
        raise
