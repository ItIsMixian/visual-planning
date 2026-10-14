"""Read-only initial-state audit; stop before any candidate dynamics step."""
import os,argparse,json,hashlib,datetime
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='egl',LIBGL_ALWAYS_SOFTWARE='1',EGL_PLATFORM='surfaceless',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
KEYS=['effector_pos','effector_yaw','gripper_contact','gripper_opening','gripper_vel','joint_pos','joint_vel']
class Observed(Exception):pass

def main():
    import h5py,hdf5plugin,torch,stable_worldmodel as swm
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(__doc__)
    for k in ['dataset','selection','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);cfg=json.loads(a.selection.read_text());selected=[s for s in cfg['scenes'] if s['scene'] in cfg['all_scene_ids']]
    class Inclusive(swm.data.HDF5Dataset):
        def load_chunk(self,ep,start,end):return super().load_chunk(ep,start,np.asarray(end)+1)
    dataset=Inclusive(a.dataset.stem,cache_dir=a.dataset.parent.resolve());rows=[]
    with h5py.File(a.dataset,swmr=True) as f:
        for s in selected:
            stored=np.concatenate([np.asarray(f['proprio_'+k][s['row']]).reshape(-1) for k in KEYS]);trials=[]
            class Policy:
                def set_env(self,env):pass
                def get_action(self,info):raise AssertionError('No action allowed in initial audit')
            class World(swm.World):
                def reset(self,seed=None,options=None):return super().reset(seed=[s['reset_seed']] if seed is None else seed,options=options)
                def step(self):
                    e=self.envs.unwrapped.envs[0].unwrapped;ob=e.compute_ob_info();actual=np.concatenate([np.asarray(ob['proprio/'+k]).reshape(-1) for k in KEYS])
                    planner=np.concatenate([np.asarray(self.infos['proprio_'+k]).reshape(-1) for k in KEYS]);np.testing.assert_array_equal(planner,stored)
                    trials.append(actual);raise Observed()
            for trial in range(2):
                world=World('swm/OGBCube-v0',num_envs=1,image_shape=(224,224),max_episode_steps=100,history_size=1,frame_skip=1,env_type='single',ob_type='states',multiview=False,width=224,height=224,visualize_info=False,terminate_at_goal=True)
                try:
                    world.set_policy(Policy());world.evaluate_from_dataset(dataset,episodes_idx=[s['episode']],start_steps=[s['start_step']],goal_offset_steps=25,eval_budget=1,save_video=False,callables=[{'method':'set_state','args':{'qpos':{'value':'qpos'},'qvel':{'value':'qvel'}}},{'method':'set_target_pos','args':{'cube_id':{'value':0,'in_dataset':False},'target_pos':{'value':'goal_privileged_block_0_pos'},'target_quat':{'value':'goal_privileged_block_0_quat'}}}])
                except Observed:pass
                finally:world.envs.close();world=None
            assert len(trials)==2
            delta=np.abs(trials[0]-stored);rows.append({'scene':s['scene'],'row':s['row'],'dataset':stored.tolist(),'actual':trials[0].tolist(),'repeat_exact':bool(np.array_equal(*trials)),'repeat_max_abs':float(np.abs(trials[0]-trials[1]).max()),'max_abs':float(delta.max()),'planner_equals_dataset':True})
            (a.output/'progress.json').write_text(json.dumps(rows));print('INITIAL_AUDIT',s['scene'],rows[-1]['repeat_exact'],rows[-1]['max_abs'],flush=True)
    (a.output/'result.json').write_text(json.dumps({'completed':True,'scenes':len(rows),'physics_steps':0,'selection_sha256':hashlib.sha256(a.selection.read_bytes()).hexdigest(),'rows':rows,'interpretation':'No scores or protocol changes. Dataset initial observation is the native planner input; sensor difference reported as protocol limitation.'},indent=2))
if __name__=='__main__':main()
