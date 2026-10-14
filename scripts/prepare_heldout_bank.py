"""Merge accepted episode files and freeze a 300-scene planar confirmation bank."""
import argparse,json,hashlib,datetime
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ['root','episodes','gate','reference-protocol','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();gate=json.loads(a.gate.read_text());assert gate['passed'],'Formal data failed distribution/overlap gate'
    import h5py,hdf5plugin
    from diagnose_lewm_planar import physical
    cfg=json.loads(a.reference_protocol.read_text());assert cfg['task'] in ['tworooms','pusht']
    partial=gate.get('semantic_initial_reuse_fraction')==1.0
    files=sorted(a.episodes.glob('episode-*/trajectory.h5'));assert len(files)==gate['pilot_episodes'];a.output.mkdir(parents=True,exist_ok=False)
    lengths=[]
    for path in files:
        assert json.loads((path.parent/'result.json').read_text())['completed']
        with h5py.File(path) as f:lengths.append(int(f['ep_len'][0]))
    offsets=np.r_[0,np.cumsum(lengths)[:-1]];total=int(sum(lengths));target=a.output/'heldout.h5'
    skip={'ep_len','ep_offset','ep_idx','episode_idx','id'}
    with h5py.File(files[0]) as first,h5py.File(target,'x') as out:
        keys=[k for k in first if k not in skip and first[k].shape[0]==lengths[0] and first[k].dtype.kind in 'biuf']
        assert all(k in keys for k in ['pixels','proprio','action'])
        for k in keys:
            d=first[k];chunks=(1,*d.shape[1:]) if k=='pixels' else True
            out.create_dataset(k,shape=(total,*d.shape[1:]),dtype=d.dtype,chunks=chunks,compression='gzip',compression_opts=1)
        out.create_dataset('ep_offset',data=offsets);out.create_dataset('ep_len',data=lengths)
        out.create_dataset('episode_idx',data=np.repeat(np.arange(len(files)),lengths))
        for path,off,n in zip(files,offsets,lengths):
            with h5py.File(path) as f:
                for k in keys:out[k][off:off+n]=f[k][:]
        out.attrs['source']=gate.get('novelty_scope','fresh source-supported generator; per-episode provenance retained')
    rng=np.random.default_rng(20261012);scenes=[];excluded=[];key='state' if cfg['task']=='pusht' else 'proprio'
    with h5py.File(target) as f:
        for sid,ep in enumerate(rng.permutation(len(files))):
            n=lengths[ep]
            if n<=25:excluded.append({'scene':sid,'episode':int(ep),'reason':'too short'});continue
            row=int(offsets[ep]+rng.integers(0,n-25));state=f[key][row];goal=f[key][row+25];item={'scene':sid,'episode':int(ep),'row':row,'initial':physical(cfg['task'],state,goal)}
            if partial:item['original_episode']=int(f['original_episode'][row])
            (excluded if item['initial']['success'] else scenes).append(item)
    assert len(scenes)>=300,('Insufficient noninitial-success scenes',len(scenes))
    reference_dataset=cfg['dataset'];reserve=scenes[300:];scenes=scenes[:300]
    cfg['reference_reset_checks']=cfg.pop('reset_checks',[])
    cfg['reset_checks_status']='fresh all-scene reset audit required before model inference'
    cfg['reference_adapter_sha256']=cfg.get('adapter_sha256')
    cfg['adapter_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cfg.update(dataset=str(target),dataset_bytes=target.stat().st_size,normalization_dataset=reference_dataset,scenes=scenes,excluded_initial_success=excluded,sampled_episodes=len(files),scene_rule='random permutation of all fresh episodes; one uniform eligible start each; goal+25; exclude initial success; first300 retained, remaining reserved',resampling_unit='episode',train_isolation='generated after frozen checkpoints; no exact trajectory/26frame overlap with supplied reference; other checkpoint training manifests not fully documented',generation_gate=str(a.gate),generation_gate_sha256=hashlib.sha256(a.gate.read_bytes()).hexdigest(),reference_protocol_sha256=hashlib.sha256(a.reference_protocol.read_bytes()).hexdigest(),frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    cfg['cluster_key']='original_episode' if partial else 'episode'
    if partial:
        cfg['train_isolation']='PARTIALLY UNSEEN: new Gaussian-noise trajectories on reused training-demo starts; no new-start generalization claim'
        cfg['scene_rule']=cfg['scene_rule'].replace('fresh episodes','new noise realizations')
        cfg['statistics']='original-demonstration cluster bootstrap10000 seed42, paired P/T/E, four exclusive groups, reversals separate'
    (a.output/'protocol.json').write_text(json.dumps(cfg,indent=2));(a.output/'reserve.json').write_text(json.dumps(reserve,indent=2))
    (a.output/'source_manifest.json').write_text(json.dumps([{'episode':i,'path':str(f),'provenance':json.loads((f.parent/'provenance.json').read_text())} for i,f in enumerate(files)],indent=2))
    (a.output/'freeze.json').write_text(json.dumps({'completed':True,'scenes':300,'generated_episodes':len(files),'selected_episodes':300,'independent_source_clusters':len({s[cfg['cluster_key']] for s in scenes}),'novelty':'partially_unseen_seen_starts' if partial else 'new_starts','reserved_scenes':len(reserve),'protocol_sha256':hashlib.sha256((a.output/'protocol.json').read_bytes()).hexdigest(),'model_results_seen':False},indent=2));print('FROZEN',len(scenes),'reserve',len(reserve),flush=True)

if __name__=='__main__':main()
