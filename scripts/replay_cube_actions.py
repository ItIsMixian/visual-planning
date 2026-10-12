"""Replay saved actions through the unchanged SWM evaluator; log physical state."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import shutil
import traceback


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root, ref, out = args.root.resolve(), args.reference.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    save = lambda n, v: (out/n).write_text(json.dumps(v, indent=2), encoding='utf-8')
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    shutil.copy2(__file__, out/'executed_script.py')
    os.environ.update(CUDA_VISIBLE_DEVICES='', MUJOCO_GL='egl', LIBGL_ALWAYS_SOFTWARE='1', EGL_PLATFORM='surfaceless')
    world = None
    try:
        import hdf5plugin
        import h5py
        import numpy as np
        import torch
        import mujoco
        import stable_worldmodel as swm
        torch.set_num_threads(4)
        assert importlib.metadata.version('stable-worldmodel') == '0.0.6'
        read = lambda n: json.loads((ref/n).read_text())
        scenes = read('scenes.json')
        ids = [s['scene'] for s in scenes if not s['success']] + [14, 25]
        assert len(set(ids)) == len(ids) == 11
        selected = [scenes[i] for i in ids]
        actions = np.asarray(read('actions.json'), dtype=np.float32)[:, ids]
        assert actions.shape == (50, 11, 5) and np.isfinite(actions).all() and (abs(actions)<=1).all()
        expected = np.asarray(read('success_trace.json'), dtype=bool)[:, ids]
        rows = [s['row'] for s in selected]
        with h5py.File(root/'data/lewm/ogbench/cube_single_expert.h5') as f:
            goals = np.stack([f['privileged_block_0_pos'][r+25] for r in rows])
            initial = np.stack([f['privileged_block_0_pos'][r] for r in rows])
        save('provenance.json', {'reference': ref.name, 'scene_ids': ids, 'script_sha256': digest(Path(__file__)),
             'input_sha256': {n:digest(ref/n) for n in ['actions.json','scenes.json','success_trace.json']},
             'versions': {n:importlib.metadata.version(n) for n in ['stable-worldmodel','mujoco','ogbench','torch']},
             'world_source_sha256': digest(Path(inspect.getfile(swm.World))),
             'protocol': 'original evaluator, same reset seeds and endpoint adapter, saved raw actions, no replanning'})
        class InclusiveDataset(swm.data.HDF5Dataset):
            def load_chunk(self, episodes_idx, start, end):
                return super().load_chunk(episodes_idx, start, np.asarray(end)+1)
        dataset = InclusiveDataset('ogbench/cube_single_expert', cache_dir=root/'data/lewm')
        class ReplayPolicy:
            def set_env(self, env): self.env = env; self.t = 0
            def get_action(self, info):
                a = actions[self.t].copy(); self.t += 1; return a
        states, success = [], []
        class RecordedWorld(swm.World):
            def reset(self, seed=None, options=None):
                return super().reset(seed=[s['reset_seed'] for s in selected] if seed is None else seed, options=options)
            def snapshot(self, step):
                records = []
                for j, wrapper in enumerate(self.envs.unwrapped.envs):
                    env = wrapper.unwrapped
                    ob = env.compute_ob_info()
                    pos = ob['privileged/block_0_pos']
                    contacts = []
                    for c in env._data.contact:
                        geom = [int(c.geom1), int(c.geom2)]
                        body = [int(env._model.geom_bodyid[g]) for g in geom]
                        contacts.append({'geom': [mujoco.mj_id2name(env._model,mujoco.mjtObj.mjOBJ_GEOM,g) for g in geom],
                                         'body': [mujoco.mj_id2name(env._model,mujoco.mjtObj.mjOBJ_BODY,b) for b in body],
                                         'distance': float(c.dist)})
                    records.append({'scene':ids[j], 'step':step, 'cube_pos':pos.tolist(), 'goal_pos':goals[j].tolist(),
                       'goal_distance_m':float(np.linalg.norm(pos-goals[j])),
                       'effector_pos':ob['proprio/effector_pos'].tolist(),
                       'gripper_opening':ob['proprio/gripper_opening'].tolist(),
                       'gripper_contact_proxy':ob['proprio/gripper_contact'].tolist(),
                       'contacts':contacts})
                states.append(records)
            def step(self):
                if not states: self.snapshot(0)
                result = super().step()
                success.append(np.asarray(self.terminateds,dtype=bool).tolist())
                self.snapshot(len(success))
                if len(success)%10==0: print('REPLAY STEP',len(success),flush=True)
                return result
        world = RecordedWorld('swm/OGBCube-v0', num_envs=11, image_shape=(224,224), max_episode_steps=100,
                    history_size=1,frame_skip=1,env_type='single',ob_type='states',multiview=False,width=224,height=224,
                    visualize_info=False,terminate_at_goal=True)
        world.set_policy(ReplayPolicy())
        metrics = world.evaluate_from_dataset(dataset,episodes_idx=[s['episode'] for s in selected],
            start_steps=[s['start_step'] for s in selected],goal_offset_steps=25,eval_budget=50,save_video=False,
            callables=[{'method':'set_state','args':{'qpos':{'value':'qpos'},'qvel':{'value':'qvel'}}},
                       {'method':'set_target_pos','args':{'cube_id':{'value':0,'in_dataset':False},
                        'target_pos':{'value':'goal_privileged_block_0_pos'},'target_quat':{'value':'goal_privileged_block_0_quat'}}}])
        save('states.json',states); save('success_trace.json',success)
        np.testing.assert_allclose(np.array([s['cube_pos'] for s in states[0]]),initial,atol=1e-10,rtol=0)
        mismatch = np.argwhere(np.asarray(success)!=expected).tolist()
        summary = []
        for j,s in enumerate(selected):
            trace = [t[j] for t in states]
            distances = [t['goal_distance_m'] for t in trace]
            z = [t['cube_pos'][2] for t in trace]
            summary.append({'scene':ids[j],'expected_success':s['success'],
                'replayed_success':bool(np.any(np.asarray(success)[:,j])),
                'initial_distance_m':distances[0],'min_distance_m':min(distances),'final_distance_m':distances[-1],
                'closest_step':int(np.argmin(distances)),'initial_z_m':z[0],'min_z_m':min(z),'max_z_m':max(z),'final_z_m':z[-1]})
        save('summary.json',summary)
        save('result.json',{'completed':True,'initial_state_match':True,'success_trace_match':not mismatch,'mismatches':mismatch,
                            'scene_ids':ids,'state_samples':len(states),'actions_per_scene':50})
        assert not mismatch, 'Replay success trace differs; do not attribute physical trace to original run'
        print(json.dumps({'completed':True,'success_trace_match':True,'scenes':11}),flush=True)
    except BaseException:
        save('failure.json',{'traceback':traceback.format_exc()});raise
    finally:
        if world is not None: world.envs.close()


if __name__ == '__main__': main()
