"""Construct a sealed Cube bank; never aggregate outcomes or run evaluation models.

The pinned CEM planner runs only to construct the original mixed62 action bank.
Existing collector and canonical v2 replayer are invoked without scientific edits.
"""
import argparse,concurrent.futures,datetime,hashlib,json,os,subprocess,sys,uuid,zipfile
from pathlib import Path


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def atomic(path,value):
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp');temp.write_text(json.dumps(value,indent=2));os.replace(temp,path)


def remaining(cfg):
    seconds=int((datetime.datetime.fromisoformat(cfg['deadline_utc'].replace('Z','+00:00'))-datetime.datetime.now(datetime.timezone.utc)).total_seconds())
    if seconds<30:raise RuntimeError('Construction deadline reached; preserve incomplete bank')
    return seconds


def select_eligible(scenes,target):
    eligible=[s for s in scenes if s['initial_goal_distance_m']>.04]
    if len(eligible)<target:raise ValueError('Insufficient eligible scenes; no outcome-driven regeneration')
    return eligible[:target]


def prepare(root,out,cfg):
    import numpy as np,h5py,hdf5plugin
    from prepare_cube_cohort import select_rows
    dest=out/'prepared'
    if (dest/'result.json').exists():
        assert json.loads((dest/'result.json').read_text())['completed'];return dest
    attempt=out/('prepare-attempt-'+uuid.uuid4().hex);attempt.mkdir();sources=[];manifest=[]
    for i in range(cfg['episodes']):
        folder=completed(out/'collection'/f'episode-{i:04d}');src=folder/'trajectory.h5'
        assert json.loads((folder/'provenance.json').read_text())['config']==cfg['generation']
        with h5py.File(src) as f:assert len(f['ep_len'])==1 and int(f['ep_len'][0])==201
        sources.append(src.resolve());manifest.append({'episode':i,'file':str(src),'sha256':sha(src),'bytes':src.stat().st_size})
    merged=attempt/'fresh.h5';offsets=np.arange(len(sources))*201;total=len(sources)*201
    with h5py.File(sources[0]) as first,h5py.File(merged,'x',libver='latest') as dst:
        for key,ds in first.items():
            if key in ['ep_idx','ep_len','ep_offset']:continue
            assert ds.shape[0]==201
            layout=h5py.VirtualLayout(shape=(total,)+ds.shape[1:],dtype=ds.dtype)
            for src,offset in zip(sources,offsets):layout[int(offset):int(offset)+201]=h5py.VirtualSource(str(src),key,shape=(201,)+ds.shape[1:])
            dst.create_virtual_dataset(key,layout)
        dst['ep_idx']=np.repeat(np.arange(len(sources)),201).astype(np.int32);dst['ep_len']=np.full(len(sources),201,np.int32);dst['ep_offset']=offsets.astype(np.int64)
    with h5py.File(merged) as f:
        rows=select_rows(f['ep_idx'][:],f['step_idx'][:],cfg['episodes'],cfg['selection_seed'],offset=25);scenes=[]
        for sid,row in enumerate(rows):
            step=int(np.asarray(f['step_idx'][row]).item());ep=int(f['ep_idx'][row]);distance=float(np.linalg.norm(f['privileged_block_0_pos'][row]-f['privileged_block_0_pos'][row+25]))
            scenes.append(dict(scene=sid,cohort_scene=sid,row=int(row),episode=ep,start_step=step,goal_step=step+25,goal_row=int(row)+25,reset_seed=42+sid,initial_goal_distance_m=distance))
    chosen=select_eligible(scenes,cfg['target_scenes']);selection=dict(scenes=chosen,all_scene_ids=[s['scene'] for s in chosen]);atomic(attempt/'selection.json',selection)
    ref=attempt/'bank-reference/batch-000';ref.mkdir(parents=True);scaler=json.loads((root/cfg['scaler']).read_text());atomic(ref/'config.json',dict(scene_ids=selection['all_scene_ids'],scenes=chosen,scaler=scaler));atomic(attempt/'dataset_manifest.json',manifest);atomic(attempt/'result.json',{'completed':True,'selected_count':len(chosen),'selection_sha256':sha(attempt/'selection.json')});attempt.rename(dest);return dest


def completed(parent):
    hits=[p for p in parent.glob('attempt-*') if (p/'result.json').exists() and json.loads((p/'result.json').read_text()).get('completed')]
    if len(hits)>1:raise RuntimeError('Duplicate complete attempts')
    return hits[0] if hits else None


def run_command(command,log,cfg):
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_','SRUN_'))};env.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with log.open('x') as f:subprocess.run(['timeout','--kill-after=15',str(remaining(cfg)),*map(str,command)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','release','output']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--episode',type=int);ap.add_argument('--episode-output',type=Path);a=ap.parse_args();cfg=json.loads((a.release/'construction.json').read_text());remaining(cfg)
    for name,h in cfg['source_hashes'].items():assert sha(a.release/name)==h,name
    assert json.loads((a.release/'generation.json').read_text())==cfg['generation']
    if a.episode is not None:
        from collect_heldout_candidates import collect
        collect(a.root,cfg['generation'],a.episode,a.episode_output);return
    a.output.mkdir(exist_ok=True,parents=True)
    import fcntl
    lock=(a.output/'construction.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (a.output/'SEALED.json').exists():print('ALREADY SEALED',flush=True);return
    if (a.output/'construction.json').exists():assert sha(a.output/'construction.json')==sha(a.release/'construction.json')
    else:(a.output/'construction.json').write_bytes((a.release/'construction.json').read_bytes())
    gate=json.loads((a.root/cfg['generation']['distribution_gate']).read_text());assert gate['passed'] and gate['acceptance_sha256']==cfg['generation']['acceptance_sha256']
    pilot=json.loads((a.root/cfg['generation']['source_pilot_config']).read_text())
    for k in ['task','policy','max_episode_steps','source_target_min_steps_constraint']:assert cfg['generation'].get(k)==pilot.get(k)
    python=a.root/'.venv-replay/bin/python'
    if not (a.output/'repeatability.json').exists():
        rep=a.output/('repeat-attempt-'+uuid.uuid4().hex)
        run_command([python,a.release/'collect_heldout_candidates.py','--root',a.root,'--config',a.release/'generation.json','--output',rep,'--repeatcheck'],a.output/(rep.name+'.log'),cfg)
        r=json.loads((rep/'repeatability.json').read_text());assert r['passed'];atomic(a.output/'repeatability.json',r)
    assert json.loads((a.output/'repeatability.json').read_text())['config_sha256']==sha(a.release/'generation.json')
    def generation(i):
        parent=a.output/'collection'/f'episode-{i:04d}';parent.mkdir(parents=True,exist_ok=True)
        if completed(parent):return
        attempt=parent/('attempt-'+uuid.uuid4().hex)
        run_command([python,a.release/'build_cube_sealed.py','--root',a.root,'--release',a.release,'--output',a.output,'--episode',i,'--episode-output',attempt],parent/(attempt.name+'.log'),cfg)
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
        for count,_ in enumerate(pool.map(generation,range(cfg['episodes'])),1):
            if count%20==0:print('COLLECTED',count,cfg['episodes'],flush=True)
    prep=prepare(a.root,a.output,cfg);ids=json.loads((prep/'selection.json').read_text())['all_scene_ids'];print('PREPARED',len(ids),flush=True)
    def capture_replay(sid):
        scene=a.output/'candidates'/f'scene-{sid:03d}';scene.mkdir(parents=True,exist_ok=True)
        captures=[p for p in scene.glob('capture-*') if (p/'result.json').exists() and json.loads((p/'result.json').read_text()).get('completed')];assert len(captures)<=1
        if not captures:
            attempt=scene/('capture-'+uuid.uuid4().hex);run_command([python,a.release/'capture_cube_cem.py','--root',a.root,'--reference',prep/'bank-reference','--dataset',prep/'fresh.h5','--scene',sid,'--output',attempt,'--exclude-expert','--candidate-mode','mixed'],scene/(attempt.name+'.log'),cfg);captures=[attempt]
        import numpy as np
        actions=np.load(captures[0]/'candidate_actions.npy',allow_pickle=False);assert actions.shape==(1,62,25,5)
        dest=a.output/'replay'/f'scene-{sid:03d}'
        if not (dest/'result.json').exists():
            attempt=a.output/'replay-attempts'/('attempt-'+uuid.uuid4().hex);attempt.parent.mkdir(exist_ok=True)
            run_command([python,a.release/'replay_cube_v2.py','--bank',a.output/'candidates','--dataset',prep/'fresh.h5','--selection',prep/'selection.json','--output',attempt,'--scene-ids',sid,'--protocol',a.release/'replay-protocol.json'],attempt.parent/(attempt.name+'.log'),cfg)
            dest.parent.mkdir(exist_ok=True);(attempt/f'scene-{sid:03d}').rename(dest)
        r=json.loads((dest/'result.json').read_text());assert r['completed'] and r['action_sha256']==sha(captures[0]/'candidate_actions.npy')
        for k in range(62):
            f=dest/f'candidate-{k:03d}.npz'
            with zipfile.ZipFile(f) as z:assert z.testzip() is None
            with np.load(f) as z:
                assert z['pixels'].shape==(25,224,224,3) and z['pixels'].dtype==np.uint8 and z['proprio'].shape==(25,19)
                assert np.array_equal(z['actions'],actions[0,k])
        return sid
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
        for count,_ in enumerate(pool.map(capture_replay,ids),1):print('REPLAY_COMPLETE',count,len(ids),flush=True)
    # Hash-only sealing. Do not compute label rates, model scores, or distances.
    manifest={str(p.relative_to(a.output)):sha(p) for p in sorted(a.output.rglob('*')) if p.is_file() and p.suffix in ['.npz','.npy','.h5','.json'] and p.name not in ['SEALED.json','manifest.json']}
    atomic(a.output/'manifest.json',manifest);seal=dict(sealed=True,seed=cfg['generation']['seed'],scenes=len(ids),candidates_per_scene=62,protocol_sha256=sha(a.release/'construction.json'),manifest_sha256=sha(a.output/'manifest.json'),sealed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model_evaluation_run=False,analysis_run=False,allowed_future_use='One baseline plus finalmethod evaluation only after final method is fixed')
    atomic(a.output/'SEALED.json',seal);print(json.dumps(seal),flush=True)


if __name__=='__main__':main()
