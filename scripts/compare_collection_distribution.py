"""Compare a fresh collection pilot to its source dataset, without model inference."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ['reference','pilot','acceptance','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--task',choices=['cube','tworoom','pusht'],required=True)
    p.add_argument('--partial-seen-starts',action='store_true');a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    assert not a.partial_seen_starts or a.task=='pusht'
    import h5py,hdf5plugin
    from scipy.stats import ks_2samp,wasserstein_distance
    from scipy.spatial import cKDTree
    cfg=json.loads(a.acceptance.read_text());rng=np.random.default_rng(20261012)
    def episode(f,start,n):
        key='qpos' if a.task=='cube' else ('state' if a.task=='pusht' else 'proprio')
        s=np.asarray(f[key][start:start+n]);ac=np.asarray(f['action'][start:start+n]);ac=ac[np.isfinite(ac).all(1)]
        if a.task=='cube':
            pos=np.asarray(f['privileged_block_0_pos'][start:start+n]);initial=np.r_[pos[0],f['proprio_effector_pos'][start]]
            # Circular angles represented by sin/cos for distribution diagnostics.
            for k in ['privileged_block_0_yaw','proprio_effector_yaw']:
                if k in f:
                    ang=np.asarray(f[k][start]).reshape(-1);initial=np.r_[initial,np.sin(ang),np.cos(ang)]
            success=lambda x,y:np.linalg.norm(pos[x]-pos[y])<=.04
        elif a.task=='pusht':
            pos=s[:,:4];initial=np.r_[s[0,:4],np.sin(s[0,4]),np.cos(s[0,4])]
            success=lambda x,y:bool(np.linalg.norm(s[x,:4]-s[y,:4])<20 and abs(np.arctan2(np.sin(s[x,4]-s[y,4]),np.cos(s[x,4]-s[y,4])))<np.pi/9)
        else:
            pos=s;initial=s[0]
            if 'pos_target' in f:initial=np.r_[initial,np.asarray(f['pos_target'][start]).reshape(-1)]
            elif 'goal_state' in f:initial=np.r_[initial,np.asarray(f['goal_state'][start]).reshape(-1)]
            success=lambda x,y:np.linalg.norm(pos[x]-pos[y])<16
        t=int(rng.integers(0,n-25)) if n>25 else None
        return {'length':n,'initial':initial,'action_norm':np.linalg.norm(ac,axis=1),'displacement':np.linalg.norm(np.diff(pos,axis=0),axis=1),'initial_success':None if t is None else bool(success(t,t+25)),'state':s,'sampled_start':t}
    def digest(s):return hashlib.sha256(np.ascontiguousarray(s,dtype='<f4').tobytes()).hexdigest()
    ref=[];whole=set();windows=set();reference_first=[]
    with h5py.File(a.reference) as f:
        offsets,idx=np.unique(f['ep_offset'][:],return_index=True);lens=f['ep_len'][:][idx]
        for i,(off,n) in enumerate(zip(offsets,lens)):
            e=episode(f,int(off),int(n));s=e.pop('state');reference_first.append(s[0]);whole.add(digest(s))
            for t in range(len(s)-25):windows.add(digest(s[t:t+26]))
            e['cluster']=i//101 if a.partial_seen_starts else i
            ref.append(e)
            if i%1000==0:print('REFERENCE',i,flush=True)
    new=[];overlaps=[];new_first=[];files=sorted(a.pilot.glob('episode-*/trajectory.h5'))
    for i,path in enumerate(files):
        assert (path.parent/'result.json').exists(),path
        with h5py.File(path) as f:e=episode(f,0,int(f['ep_len'][0]))
        s=e.pop('state');new_first.append(s[0]);matches=[t for t in range(len(s)-25) if digest(s[t:t+26]) in windows]
        if digest(s) in whole or matches:overlaps.append({'episode':path.parent.name,'full':digest(s) in whole,'windows':matches})
        e['file']=str(path)
        e['cluster']=json.loads((path.parent/'provenance.json').read_text())['original_episode_id'] if a.partial_seen_starts else i
        new.append(e)
    assert new,'No completed pilot episodes'
    def distribution(x,y,limits,hist=False):
        x=np.asarray(x,float);y=np.asarray(y,float);scale=float(x.std());delta=abs(float(y.mean()-x.mean()))
        if scale<1e-8:
            exact=bool(np.max(abs(y-x.mean()))<=cfg['reproduction_tolerances']['state_atol']);return {'constant_reference':True,'passed':exact,'reference_mean':float(x.mean()),'new_mean':float(y.mean())}
        d={'reference_mean':float(x.mean()),'new_mean':float(y.mean()),'relative_mean_difference':delta/max(abs(float(x.mean())),1e-8),'absolute_standardized_mean_difference':delta/scale,'normalized_wasserstein':float(wasserstein_distance(x,y)/scale),'ks':float(ks_2samp(x,y).statistic)}
        if hist:
            edges=np.unique(np.r_[-np.inf,np.quantile(x,np.linspace(0,1,21)),np.inf]);hx=np.histogram(x,edges)[0]/len(x);hy=np.histogram(y,edges)[0]/len(y);d['histogram_total_variation']=float(abs(hx-hy).sum()/2);d['histogram']={'edges':[None if not np.isfinite(v) else float(v) for v in edges],'reference':hx.tolist(),'new':hy.tolist()}
        d['passed']=all(d[k.removesuffix('_max')]<=v for k,v in limits.items());return d
    metrics=cfg['metrics'];checks={}
    for k,m,hist in [('length','episode_length',False),('action_norm','action_norm',True),('displacement','per_step_task_displacement',False)]:
        x=np.asarray([e[k] for e in ref]) if k=='length' else np.concatenate([e[k] for e in ref]);y=np.asarray([e[k] for e in new]) if k=='length' else np.concatenate([e[k] for e in new]);checks[m]=distribution(x,y,metrics[m],hist)
    x=np.stack([e['initial'] for e in ref]);y=np.stack([e['initial'] for e in new]);assert x.shape[1]==y.shape[1],(x.shape,y.shape)
    checks['initial_state']=[distribution(x[:,i],y[:,i],metrics['initial_continuous_state_each_coordinate']) for i in range(x.shape[1])]
    x=np.array([e['initial_success'] for e in ref if e['initial_success'] is not None],float);y=np.array([e['initial_success'] for e in new if e['initial_success'] is not None],float)
    boot=np.random.default_rng(42);diff=[]
    if a.partial_seen_starts:
        def sums_by_cluster(episodes):
            groups={}
            for e in episodes:
                if e['initial_success'] is not None:groups.setdefault(e['cluster'],[]).append(e['initial_success'])
            return np.array([[sum(v),len(v)] for v in groups.values()],float)
        old_groups,new_groups=sums_by_cluster(ref),sums_by_cluster(new)
        for _ in range(10000):
            old=old_groups[boot.integers(len(old_groups),size=len(old_groups))].sum(0);fresh=new_groups[boot.integers(len(new_groups),size=len(new_groups))].sum(0);diff.append(float(fresh[0]/fresh[1]-old[0]/old[1]))
    else:
        for _ in range(10000):diff.append(float(boot.choice(y,len(y)).mean()-boot.choice(x,len(x)).mean()))
    ci=np.quantile(diff,[.025,.975]);lim=metrics['initial_success'];checks['initial_success']={'reference':float(x.mean()),'new':float(y.mean()),'difference':float(y.mean()-x.mean()),'ci95':ci.tolist(),'passed':bool(abs(y.mean()-x.mean())<=lim['absolute_rate_difference_max'] and ci[0]>=lim['episode_bootstrap_95_difference_interval_must_be_within'][0] and ci[1]<=lim['episode_bootstrap_95_difference_interval_must_be_within'][1])}
    x=np.stack(reference_first);y=np.stack(new_first);scale=x.std(0);scale=np.where(scale<1e-8,1,scale);dist,nearest=cKDTree(x/scale).query(y/scale)
    base_ids=np.random.default_rng(42).permutation(len(x));half=len(x)//2;base=cKDTree(x[base_ids[:half]]/scale).query(x[base_ids[half:]]/scale)[0]
    numerical=[v['passed'] for k,v in checks.items() if k!='initial_state']+[v['passed'] for v in checks['initial_state']]
    r={'completed':True,'task':a.task,'reference_episodes':len(ref),'pilot_episodes':len(new),'pilot_eligible_noninitial_success':sum(e['initial_success'] is False for e in new),'acceptance_sha256':hashlib.sha256(a.acceptance.read_bytes()).hexdigest(),'checks':checks,'exact_overlap':overlaps,'nearest_initial_state':{'standardized_distances':dist.tolist(),'nearest_reference_episode':nearest.tolist(),'reference_disjoint_split_quantiles':np.quantile(base,[0,.1,.5,.9,1]).tolist(),'new_quantiles':np.quantile(dist,[0,.1,.5,.9,1]).tolist(),'raw_l2':np.linalg.norm(y-x[nearest],axis=1).tolist()},'passed':bool(all(numerical) and not overlaps and len(new)>=cfg['minimum_pilot_episodes']),'limits':'Observed distribution gate, not proof of identical distributions; collector release version still requires source evidence'}
    r['novelty_scope']='new noise trajectories on reused training demonstration starts; partially unseen, not independent new-start heldout' if a.partial_seen_starts else 'freshly generated starts; exact overlap checked against supplied reference only'
    r['semantic_initial_reuse_fraction']=1.0 if a.partial_seen_starts else None
    r['new_source_clusters']=len({e['cluster'] for e in new})
    (a.output/'result.json').write_text(json.dumps(r,indent=2));print('GATE',r['passed'],checks['initial_success'],flush=True)

if __name__=='__main__':main()
