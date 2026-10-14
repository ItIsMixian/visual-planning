"""Validate fresh collection, describe distributions and select the frozen cohort."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from prepare_cube_cohort import select_rows


def describe(x):
    x=np.asarray(x,dtype=float)
    return dict(n=len(x),mean=x.mean(0).tolist(),std=x.std(0).tolist(),
                quantiles=np.quantile(x,[0,.05,.25,.5,.75,.95,1],axis=0).tolist())


def main():
    p=argparse.ArgumentParser(__doc__)
    for key in ['root','collection','protocol','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--generation-config',type=Path)
    p.add_argument('--acceptance-result',type=Path)
    p.add_argument('--materialize',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import h5py,hdf5plugin
    cfg=json.loads(a.protocol.read_text());sha=hashlib.sha256(a.protocol.read_bytes()).hexdigest()
    generation=json.loads(a.generation_config.read_text()) if a.generation_config else None
    if generation is not None:
        assert a.acceptance_result and json.loads(a.acceptance_result.read_text())['passed']
        assert generation['phase']=='formal' and generation['episodes']==cfg['episodes']
    sources=[];lengths=[];initial=[];qposes=[];actionnorm=[];manifest=[]
    for i in range(cfg['episodes']):
        folder=a.collection/f'episode-{i:04d}';result=json.loads((folder/'result.json').read_text())
        assert result['completed']
        if generation is None:assert result['protocol_sha256']==sha
        else:assert json.loads((folder/'provenance.json').read_text())['config']==generation
        source=(folder/'trajectory.h5').resolve();sources.append(source)
        with h5py.File(source) as f:
            assert len(f['ep_len'])==1;lengths.append(int(f['ep_len'][0]));assert lengths[-1]==201
            initial.append(f['privileged_block_0_pos'][0]);qposes.append(f['qpos'][0])
            acts=f['action'][:];actionnorm.extend(np.linalg.norm(acts[np.isfinite(acts).all(1)],axis=1).tolist())
        manifest.append(dict(episode=i,file=str(source),bytes=source.stat().st_size,sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    offsets=np.r_[0,np.cumsum(lengths)[:-1]];total=sum(lengths)
    merged=a.output/'fresh.h5'
    with h5py.File(sources[0]) as first,h5py.File(merged,'x',libver='latest') as dst:
        for key,ds in first.items():
            if key in ['ep_idx','ep_len','ep_offset']:continue
            assert ds.shape[0]==201,(key,ds.shape)
            if a.materialize:
                chunks=(1,)+ds.shape[1:] if key=='pixels' else True
                target=dst.create_dataset(key,shape=(total,)+ds.shape[1:],dtype=ds.dtype,chunks=chunks,compression='gzip',compression_opts=1)
                for src,offset,n in zip(sources,offsets,lengths):
                    with h5py.File(src) as f:target[int(offset):int(offset)+n]=f[key][:]
            else:
                layout=h5py.VirtualLayout(shape=(total,)+ds.shape[1:],dtype=ds.dtype)
                for src,offset,n in zip(sources,offsets,lengths):
                    virtual=h5py.VirtualSource(str(src),key,shape=(n,)+ds.shape[1:])
                    layout[int(offset):int(offset)+n]=virtual
                dst.create_virtual_dataset(key,layout)
        dst['ep_idx']=np.repeat(np.arange(len(lengths)),lengths).astype(np.int32)
        dst['ep_len']=np.array(lengths,np.int32);dst['ep_offset']=offsets.astype(np.int64)
    with h5py.File(merged) as f:
        ep=f['ep_idx'][:];steps=f['step_idx'][:].reshape(-1)
        rows=select_rows(ep,steps,cfg['episodes'],cfg['selection']['seed'],offset=25)
        scenes=[]
        for i,row in enumerate(rows):
            dist=float(np.linalg.norm(f['privileged_block_0_pos'][row]-f['privileged_block_0_pos'][row+25]))
            scenes.append(dict(scene=i,cohort_scene=i,row=int(row),episode=int(ep[row]),start_step=int(steps[row]),
                goal_step=int(steps[row])+25,goal_row=int(row)+25,reset_seed=42+i,initial_goal_distance_m=dist))
    selected=[s for s in scenes if s['initial_goal_distance_m']>.04]
    if generation is not None:assert len(selected)>=300,('Insufficient eligible scenes',len(selected))
    with h5py.File(a.root/'data/lewm/ogbench/cube_single_expert.h5') as old:
        oldlengths=old['ep_len'][:];oldoffset=old['ep_offset'][:].astype(int)
        oldinitial=np.stack([old['privileged_block_0_pos'][i] for i in oldoffset])
        oldq={np.round(old['qpos'][i],6).tobytes() for i in oldoffset}
        oldactions=old['action'][:];oldnorm=np.linalg.norm(oldactions[np.isfinite(oldactions).all(1)],axis=1)
    oldselection=json.loads((a.root/'runs/cube-cohort-300-001/selection.json').read_text())
    olddist=np.array([s['initial_goal_distance_m'] for s in oldselection['scenes']])
    summary=dict(protocol_sha256=sha,old=dict(episode_length=describe(oldlengths),initial_cube_xyz=describe(oldinitial),action_norm=describe(oldnorm),
                  sampled_scenes=len(olddist),initial_success=int((olddist<=.04).sum())),
                 new=dict(episode_length=describe(lengths),initial_cube_xyz=describe(initial),action_norm=describe(actionnorm),
                  sampled_scenes=len(scenes),initial_success=len(scenes)-len(selected),eligible=len(selected),
                  initial_qpos_matches_old_at_6_decimals=sum(np.round(q,6).tobytes() in oldq for q in qposes)),
                 interpretation='Descriptive distribution comparison; no outcome-dependent changes; fresh random episodes are not automatically OOD.')
    scaler=json.loads((a.root/'runs/cube-swm-standard-s2-001/scaler.json').read_text())
    reference=a.output/'bank-reference/batch-000';reference.mkdir(parents=True)
    (reference/'config.json').write_text(json.dumps(dict(scene_ids=[s['scene'] for s in selected],scenes=selected,scaler=scaler),indent=2))
    for name,obj in [('selection.json',dict(scenes=scenes,all_scene_ids=[s['scene'] for s in selected],protocol_sha256=sha)),
                     ('distribution.json',summary),('dataset_manifest.json',manifest)]:
        (a.output/name).write_text(json.dumps(obj,indent=2))
    (a.output/'result.json').write_text(json.dumps(dict(completed=True,episodes=len(sources),eligible=len(selected),protocol_sha256=sha)))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
