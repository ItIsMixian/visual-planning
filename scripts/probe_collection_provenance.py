"""Bounded reconstruction probes; never certify a generator from one episode."""
import argparse,os,json,hashlib,inspect
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1')
import numpy as np

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    import h5py,hdf5plugin,stable_worldmodel as swm,torch
    torch.set_num_threads(2)
    from stable_worldmodel.envs.ogbench import ExpertPolicy as Cube
    from stable_worldmodel.envs.two_room import ExpertPolicy as TwoRoom
    base_seed=int(np.random.default_rng(3072).integers(0,1000000));results=[]
    for task,variant in [('cube','plan_oracle'),('cube','markov_oracle'),('tworoom','noise2')]:
        np.random.seed(3072)
        cfg=dict(num_envs=1,max_episode_steps=200 if task=='cube' else 100,image_shape=(224,224))
        if task=='cube':cfg.update(env_type='single',ob_type='states',multiview=False,width=224,height=224,visualize_info=False,terminate_at_goal=False,mode='data_collection')
        else:cfg.update(render_mode='rgb_array')
        world=swm.World('swm/OGBCube-v0' if task=='cube' else 'swm/TwoRoom-v1',**cfg)
        policy=Cube(policy_type=variant,action_noise=.1,min_norm=.4,seed=3072) if task=='cube' else TwoRoom(action_noise=2.0,action_repeat_prob=.05,seed=3072)
        world.set_policy(policy)
        data={};actions=[]
        try:
            world.reset(seed=base_seed)
            info=world.infos
            for t in range(cfg['max_episode_steps']+1):
                for k in ['qpos','qvel','privileged_block_0_pos','privileged_target_block_pos','proprio_effector_pos','proprio','state','goal_state','pos_agent','pos_target','distance_to_target']:
                    if k in info:
                        v=np.asarray(info[k]);v=v[:,0] if v.ndim>=3 and v.shape[1]==1 else v
                        data.setdefault(k,[]).append(v[0].copy())
                if t<3 and 'pixels' in info:
                    v=np.asarray(info['pixels']);v=v[:,0] if v.ndim==5 and v.shape[1]==1 else v
                    data.setdefault('pixels_first3',[]).append(v[0].copy())
                if t==cfg['max_episode_steps']:break
                action=policy.get_action(info)
                actions.append(np.asarray(action)[0].copy())
                _,_,term,trunc,info=world.envs.step(action)
                if task=='tworoom' and bool(np.asarray(term)[0] or np.asarray(trunc)[0]):
                    for k in list(data):
                        if k in info:
                            v=np.asarray(info[k]);v=v[:,0] if v.ndim>=3 and v.shape[1]==1 else v
                            data[k].append(v[0].copy())
                    break
            arrays={k:np.stack(v) for k,v in data.items()};arrays['action']=np.stack(actions)
            np.savez_compressed(a.output/f'{task}-{variant}.npz',**arrays)
            source='data/lewm/ogbench/cube_single_expert.h5' if task=='cube' else 'data/lewm/tworoom.h5'
            r={'task':task,'variant':variant,'environment_seed':base_seed,'global_seed':3072,'policy_seed_assumption':3072,'original_policy_rng_not_recorded':True,'steps':len(actions),'mean_action_norm':float(np.linalg.norm(arrays['action'],axis=1).mean()),'fields':{}}
            with h5py.File(a.root/source) as f:
                for k in arrays:
                    target='pixels' if k=='pixels_first3' else k
                    if target not in f:continue
                    x=arrays[k];y=f[target][:len(x)];x=np.squeeze(x);y=np.squeeze(y)
                    assert x.shape==y.shape,(target,x.shape,y.shape)
                    equal=np.isclose(x,y,rtol=0,atol=0 if target=='pixels' else 1e-6,equal_nan=True).reshape(len(x),-1).all(1)
                    r['fields'][target]={'initial_max_abs':float(np.nanmax(abs(x[0].astype(float)-y[0].astype(float)))),'max_abs':float(np.nanmax(abs(x.astype(float)-y.astype(float)))),'first_divergent_frame':None if equal.all() else int(np.flatnonzero(~equal)[0])}
            results.append(r);print(json.dumps(r),flush=True)
        finally:world.close()
    (a.output/'result.json').write_text(json.dumps({'completed':True,'results':results,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))

if __name__=='__main__':main()
