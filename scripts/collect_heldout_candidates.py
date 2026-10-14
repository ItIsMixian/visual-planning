"""Source-supported expert collection pilots with explicit random streams.

Passing a pilot does not identify the unpublished original collection commit.
Never edits installed baseline packages. Formal use requires a separate gate.
"""
import argparse,os,json,hashlib,inspect,copy,time,traceback
from pathlib import Path

def collect(root,cfg,index,out,repeat=False):
    import numpy as np,torch,h5py,hdf5plugin,gymnasium as gym
    import stable_worldmodel as swm
    from stable_worldmodel import spaces
    task=cfg['task'];torch.set_num_threads(cfg.get('threads',2))
    seeds=np.random.SeedSequence([cfg['seed'],index]).generate_state(3).tolist()
    np.random.seed(seeds[2]);world=None;start=time.monotonic()
    kwargs=dict(num_envs=1,max_episode_steps=cfg['max_episode_steps'],image_shape=(224,224))
    if task=='cube':
        from stable_worldmodel.envs.ogbench import ExpertPolicy
        from stable_worldmodel.envs.ogbench.cube_env import DEFAULT_VARIATIONS
        kwargs.update(env_type='single',ob_type='states',multiview=False,width=224,height=224,visualize_info=False,terminate_at_goal=False,mode='data_collection')
        env_id='swm/OGBCube-v0'
    elif task=='tworoom':
        from stable_worldmodel.envs.two_room import ExpertPolicy
        kwargs.update(render_mode='rgb_array');env_id='swm/TwoRoom-v1'
    else:raise ValueError(task)
    out.mkdir(parents=True,exist_ok=False)
    try:
        world=swm.World(env_id,**kwargs);options=None
        if task=='tworoom' and cfg.get('source_target_min_steps_constraint',False):
            # Public Feb1/Feb12 source applied this existing constraint. Feb13
            # commented it out; restore through the instance space API only.
            u=world.envs.envs[0].unwrapped
            u.variation_space['target']['position'].constrain_fn=u._constrain_target_by_min_steps
        if task=='cube':
            # SWM0.0.6 CubeEnv.reset discards its seed and reseeds variation
            # sampling with None. Sample that same space explicitly, then supply
            # its values through the supported options API. Seed base RNG too.
            u=world.envs.envs[0].unwrapped
            gym.Env.reset(u,seed=seeds[0]);u.action_space.seed(seeds[0])
            spaces.reset_variation_space(u.variation_space,seed=seeds[0],default_variations=DEFAULT_VARIATIONS)
            values=copy.deepcopy(u.variation_space.value)
            options={'variation':[],'variation_values':values}
        np.random.seed(seeds[2])
        policy=ExpertPolicy(seed=seeds[1],**cfg['policy']);world.set_policy(policy)
        source_paths=[Path(__file__),Path(inspect.getfile(swm.World)),Path(inspect.getfile(ExpertPolicy)),Path(inspect.getfile(type(world.envs.envs[0].unwrapped)))]
        provenance={'task':task,'episode':index,'seeds':{'environment':seeds[0],'policy':seeds[1],'numpy_global':seeds[2]},'config':cfg,'repeatability_run':repeat,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},'seed_adapter':'explicit Gym base RNG and source-space values via reset options' if task=='cube' else 'native reset seed','original_collection_identity':'candidate based on historical public code; not certified original release'}
        (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
        world.record_dataset('trajectory',episodes=1,seed=seeds[0],cache_dir=out,options=options)
        with h5py.File(out/'trajectory.h5') as f:
            assert int(f['ep_len'][0])>0  # Preserve short episodes; scene eligibility is a later operation.
            actions=f['action'][:];valid=np.isfinite(actions).all(1)
            result={'completed':True,'episode':index,'frames':int(f['ep_len'][0]),'mean_action_norm':float(np.linalg.norm(actions[valid],axis=1).mean()),'seconds':time.monotonic()-start}
        (out/'result.json').write_text(json.dumps(result,indent=2));return result
    except Exception:
        (out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc()}));raise
    finally:
        if world is not None:world.close()

def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ['root','config','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--repeatcheck',action='store_true');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',OMP_NUM_THREADS='2')
    cfg=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=True)
    if cfg.get('phase')=='formal':
        gate=json.loads((a.root/cfg['distribution_gate']).read_text())
        assert gate['passed'] and gate['acceptance_sha256']==cfg['acceptance_sha256']
        pilot=json.loads((a.root/cfg['source_pilot_config']).read_text())
        for key in ['task','policy','max_episode_steps','source_target_min_steps_constraint']:
            assert cfg.get(key)==pilot.get(key),('Unvalidated generator change',key)
    if a.repeatcheck:
        import h5py,hdf5plugin,numpy as np
        for i in range(2):collect(a.root,cfg,0,a.output/f'repeat-{i}',True)
        keys=['action','qpos','qvel','privileged_block_0_pos','proprio','pixels']
        matches={}
        with h5py.File(a.output/'repeat-0/trajectory.h5') as x,h5py.File(a.output/'repeat-1/trajectory.h5') as y:
            for k in keys:
                if k in x:matches[k]=bool(np.array_equal(x[k][:],y[k][:],equal_nan=True))
        r={'completed':True,'passed':all(matches.values()),'fields_exact':matches,'config_sha256':hashlib.sha256(a.config.read_bytes()).hexdigest()};(a.output/'repeatability.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
        if not r['passed']:raise RuntimeError('Repeatability failed; do not generate pilot')
    else:
        gate=json.loads((a.root/cfg['repeatability_gate']).read_text());assert gate['passed'];assert gate['config_sha256']==hashlib.sha256(a.config.read_bytes()).hexdigest()
        for i in range(a.worker,cfg['episodes'],a.workers):
            r=collect(a.root,cfg,i,a.output/f'episode-{i:04d}');print(json.dumps(r),flush=True)

if __name__=='__main__':main()
