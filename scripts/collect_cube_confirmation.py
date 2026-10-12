"""Collect precommitted independent Cube episodes with the installed SWM expert."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ['root','protocol','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=10)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1')
    import numpy as np
    import h5py,hdf5plugin
    import stable_worldmodel as swm
    from stable_worldmodel.envs.ogbench import ExpertPolicy
    import inspect,importlib.metadata
    cfg=json.loads(a.protocol.read_text());digest=hashlib.sha256(a.protocol.read_bytes()).hexdigest()
    assert importlib.metadata.version('stable-worldmodel')=='0.0.6'
    with h5py.File(a.root/'data/lewm/ogbench/cube_single_expert.h5') as f:
        oldseeds=set(map(int,np.asarray(f['seed'][:]).reshape(-1))) if 'seed' in f else None
    for i in range(a.shard,cfg['episodes'],a.shards):
        seeds=np.random.SeedSequence([cfg['collection_seed'],i]).generate_state(2).tolist()
        if oldseeds is not None:assert seeds[0] not in oldseeds
        episode=a.output/f'episode-{i:04d}';episode.mkdir(exist_ok=False);start=time.monotonic()
        world=None
        provenance={'episode':i,'env_seed':seeds[0],'policy_seed':seeds[1],'protocol_sha256':digest,'old_seed_comparison_available':oldseeds is not None,
                    'source_hashes':{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in [Path(__file__),Path(inspect.getfile(swm.World)),Path(inspect.getfile(ExpertPolicy))]},
                    'versions':{k:importlib.metadata.version(k) for k in ['stable-worldmodel','ogbench','mujoco','numpy']}}
        (episode/'provenance.json').write_text(json.dumps(provenance,indent=2))
        try:
            world=swm.World('swm/OGBCube-v0',num_envs=1,max_episode_steps=200,image_shape=(224,224),
                env_type='single',ob_type='states',multiview=False,width=224,height=224,
                visualize_info=False,terminate_at_goal=False,mode='data_collection')
            world.set_policy(ExpertPolicy(seed=seeds[1]))
            world.record_dataset('trajectory',episodes=1,seed=seeds[0],cache_dir=episode)
            with h5py.File(episode/'trajectory.h5') as f:
                assert len(f['ep_len'])==1 and int(f['ep_len'][0])==201
                np.testing.assert_array_equal(np.asarray(f['step_idx'][:]).reshape(-1),np.arange(201))
                assert np.isfinite(f['action'][:200]).all()
            (episode/'result.json').write_text(json.dumps({'completed':True,'seconds':time.monotonic()-start,'protocol_sha256':digest}))
            print('EPISODE COMPLETE',i,round(time.monotonic()-start,2),flush=True)
        except Exception:
            import traceback
            (episode/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc()}));raise
        finally:
            if world is not None:world.close()
    print('SHARD COMPLETE',a.shard,flush=True)


if __name__=='__main__':main()
