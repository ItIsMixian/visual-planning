"""Add complete proprio to frozen Cube replays; audit physical equivalence.

Replay semantics are copied from diagnose_cube_candidates.py. This adds an
observable for a proprio-conditioned model, without changing any candidate.
"""
import argparse,hashlib,json,os
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='egl',LIBGL_ALWAYS_SOFTWARE='1',EGL_PLATFORM='surfaceless')
import numpy as np

KEYS=['effector_pos','effector_yaw','gripper_contact','gripper_opening','gripper_vel','joint_pos','joint_vel']


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ['bank','dataset','selection','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--audit-candidates',type=int,default=2);p.add_argument('--limit',type=int);p.add_argument('--audit-only',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import torch,stable_worldmodel as swm,hdf5plugin,h5py
    torch.set_num_threads(a.threads);torch.manual_seed(42)
    class InclusiveDataset(swm.data.HDF5Dataset):
        def load_chunk(self,episodes_idx,start,end):return super().load_chunk(episodes_idx,start,np.asarray(end)+1)
    dataset=InclusiveDataset(a.dataset.stem,cache_dir=a.dataset.resolve().parent)
    ids=json.loads(a.selection.read_text())['all_scene_ids'][a.shard::a.shards]
    if a.limit:ids=ids[:a.limit]
    for sid in ids:
        dest=a.output/f'scene-{sid:03d}';dest.mkdir()
        scene=a.bank/f'scene-{sid:03d}'
        def complete(stage):
            matches=[f for f in scene.glob(stage+'-*') if (f/'result.json').exists() and json.loads((f/'result.json').read_text()).get('completed')]
            assert len(matches)==1;return matches[0]
        capture,replay=complete('capture'),complete('replay')
        cfg=json.loads((capture/'config.json').read_text());selected=cfg['scenes'][0]
        actions=np.load(capture/'candidate_actions.npy',allow_pickle=False);assert actions.shape==(1,62,25,5)
        records=json.loads((replay/'measurements.json').read_text())
        expected={(r['candidate'],r['step']):r['actual_distance_m'] for r in records}
        traces=json.loads((replay/'physical_states.json').read_text())
        old_physical={(r['candidate'],r['step']):r for batch in traces for r in batch}
        with h5py.File(a.dataset) as f:goal_pos=f['privileged_block_0_pos'][selected['row']+25]
        all_props=[];image_checks=0;exact_frames=0
        for k,name in enumerate(cfg['candidates']):
            if a.audit_only and k>=a.audit_candidates:break
            props=[];pixels=[];distances=[];observed=[];raw_states=[];full_props=[]
            class Policy:
                def set_env(self,env):self.t=0
                def get_action(self,info):
                    value=actions[:,k,self.t].copy();self.t+=1;return value
            class World(swm.World):
                def reset(self,seed=None,options=None):return super().reset(seed=[selected['reset_seed']] if seed is None else seed,options=options)
                def step(self):
                    result=super().step();e=self.envs.unwrapped.envs[0].unwrapped;info=e.compute_ob_info()
                    raw_states.append(np.concatenate([e._data.qpos.copy(),e._data.qvel.copy()]))
                    full_props.append(np.concatenate([np.asarray(info['proprio/'+key]).reshape(-1) for key in KEYS]))
                    distances.append(float(np.linalg.norm(info['privileged/block_0_pos']-goal_pos)))
                    observed.append({key:np.asarray(info['proprio/'+key]).reshape(-1).tolist() for key in ['effector_pos','effector_yaw','gripper_opening']})
                    if len(distances)%5==0:
                        v=np.concatenate([np.asarray(info['proprio/'+key]).reshape(-1) for key in KEYS]).astype(np.float32)
                        assert v.shape==(19,);props.append(v);pixels.append(self.infos['pixels'][0,-1].copy())
                    return result
            world=World('swm/OGBCube-v0',num_envs=1,image_shape=(224,224),max_episode_steps=100,history_size=1,frame_skip=1,
                env_type='single',ob_type='states',multiview=False,width=224,height=224,visualize_info=False,terminate_at_goal=True)
            try:
                world.set_policy(Policy());world.evaluate_from_dataset(dataset,episodes_idx=[selected['episode']],start_steps=[selected['start_step']],goal_offset_steps=25,eval_budget=25,save_video=False,callables=[
                    {'method':'set_state','args':{'qpos':{'value':'qpos'},'qvel':{'value':'qvel'}}},
                    {'method':'set_target_pos','args':{'cube_id':{'value':0,'in_dataset':False},'target_pos':{'value':'goal_privileged_block_0_pos'},'target_quat':{'value':'goal_privileged_block_0_quat'}}}])
            finally:
                world.envs.close()
                world=None
            assert len(distances)==25
            with np.load(replay/f'{name}_actual.npz',allow_pickle=False) as f:old_pixels=f['pixels'][0].copy()
            delta=np.abs(np.stack(pixels).astype(np.int16)-old_pixels.astype(np.int16))
            physical_errors=[];component_errors={}
            for step,item in enumerate(observed,1):
                old=old_physical[(name,step)]
                for key,old_key in [('effector_pos','effector_pos'),('effector_yaw','effector_yaw'),('gripper_opening','gripper_joint_normalized')]:
                    component_errors[key]=max(component_errors.get(key,0.),float(np.max(np.abs(np.asarray(item[key])-np.asarray(old[old_key]).reshape(-1)))))
                physical_errors.append(max(float(np.max(np.abs(np.asarray(item[k])-np.asarray(old[j]).reshape(-1)))) for k,j in [('effector_pos','effector_pos'),('effector_yaw','effector_yaw'),('gripper_opening','gripper_joint_normalized')]))
            audit=dict(candidate=name,pixel_max=int(delta.max()),pixel_mae=float(delta.mean()),pixel_nonzero=int(np.count_nonzero(delta)),
                       component_errors=component_errors,tracked_proprio_max_abs=max(physical_errors),distance_max_abs=max(abs(distances[s-1]-expected[(name,s)]) for s in [5,10,15,20,25]))
            (dest/f'{k:03d}-audit.json').write_text(json.dumps(audit,indent=2))
            if a.audit_only:
                np.savez_compressed(dest/f'{k:03d}-audit_arrays.npz',new_pixels=np.stack(pixels),old_pixels=old_pixels,proprio=np.stack(props),distances=distances,raw_states=np.stack(raw_states),full_props=np.stack(full_props))
                print(json.dumps(audit),flush=True);continue
            # Cross-node MuJoCo rasterization can differ at isolated edge pixels.
            # Scoring always uses the ORIGINAL archived images, never these.
            # These tolerances are for the additional proprio replay, fixed
            # before JEPA-WM model outcomes; candidate/endpoint rules unchanged.
            assert audit['tracked_proprio_max_abs']<=1e-8,audit
            assert audit['distance_max_abs']<=1e-8,audit
            assert audit['pixel_mae']<=.01 and audit['pixel_nonzero']/delta.size<=1e-4,audit
            exact_frames+=int(np.all(delta==0,axis=(1,2,3)).sum())
            all_props.append(np.stack(props));image_checks+=5
        if a.audit_only:continue
        np.save(dest/'proprio.npy',np.stack(all_props))
        (dest/'result.json').write_text(json.dumps(dict(completed=True,scene=sid,candidates=62,image_frames_audited=image_checks,image_frames_identical=exact_frames,
            physical_distance_match=True,keys=KEYS,action_sha256=hashlib.sha256((capture/'candidate_actions.npy').read_bytes()).hexdigest(),
            tolerance=dict(physical_absolute=1e-8,pixel_mae=.01,pixel_nonzero_fraction=1e-4),
            scoring_images='Original frozen bank images; supplementary renders are never used for model scoring',
            note='Full proprio addition only; same actions, initial state, reset seeds and endpoints. Cross-node render differences recorded.'),indent=2))
        print('COMPLETE',sid,flush=True)
    (a.output/'result.json').write_text(json.dumps(dict(completed=True,scenes=len(ids),audit_only=a.audit_only)))


if __name__=='__main__':main()
