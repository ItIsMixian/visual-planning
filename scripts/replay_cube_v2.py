"""Replay immutable Cube actions with canonical full-state reset; no model loads."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES='', MUJOCO_GL='egl', LIBGL_ALWAYS_SOFTWARE='1',
                  EGL_PLATFORM='surfaceless', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
import numpy as np
from cube_replay_state import RESET_RULE, reset_canonical, snapshot


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def completed_stage(scene, prefix):
    hits = [p for p in scene.glob(prefix+'-*') if (p/'result.json').exists()
            and json.loads((p/'result.json').read_text()) .get('completed')]
    if len(hits) != 1:
        raise ValueError(f'Expected one complete {prefix}: {scene}, got {hits}')
    return hits[0]


def main():
    p = argparse.ArgumentParser(__doc__)
    for k in ('bank','dataset','selection','output'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--scene-ids', type=int, nargs='+')
    p.add_argument('--candidate-indices', type=int, nargs='+')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--reverse', action='store_true')
    p.add_argument('--protocol', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    import hdf5plugin, h5py, stable_worldmodel as swm, torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    class Inclusive(swm.data.HDF5Dataset):
        def load_chunk(self, ep, start, end):
            return super().load_chunk(ep, start, np.asarray(end)+1)
    dataset = Inclusive(a.dataset.stem, cache_dir=a.dataset.resolve().parent)
    ids = json.loads(a.selection.read_text())['all_scene_ids']
    ids = a.scene_ids if a.scene_ids is not None else ids[a.shard::a.shards]
    indices = a.candidate_indices if a.candidate_indices is not None else list(range(62))
    if a.reverse:
        ids, indices = ids[::-1], indices[::-1]
    source_hashes = {name: sha(Path(__file__).with_name(name)) for name in ('replay_cube_v2.py','cube_replay_state.py')}
    if a.protocol:
        frozen = json.loads(a.protocol.read_text())
        assert frozen['reset_rule'] == RESET_RULE
        assert frozen['source_hashes'] == source_hashes
    identity = dict(reset_rule=RESET_RULE, source_hashes=source_hashes,
        protocol_sha256=sha(a.protocol) if a.protocol else None,
        selection_sha256=sha(a.selection), host=platform.node(), machine=platform.machine(),
        versions={k:importlib.metadata.version(k) for k in ('mujoco','ogbench','stable-worldmodel','numpy')},
        scene_ids=ids, candidate_indices=indices, scoring=False)
    (a.output/'identity.json').write_text(json.dumps(identity, indent=2))
    with h5py.File(a.dataset, 'r', swmr=True) as f:
        for sid in ids:
            scene = a.bank/f'scene-{sid:03d}'
            capture = completed_stage(scene,'capture')
            cfg = json.loads((capture/'config.json').read_text())
            s = cfg['scenes'][0]
            actions = np.load(capture/'candidate_actions.npy', allow_pickle=False)
            assert actions.shape == (1,62,25,5)
            row = s['row']
            qpos,qvel = f['qpos'][row],f['qvel'][row]
            gp,gq = f['privileged_block_0_pos'][row+25],f['privileged_block_0_quat'][row+25]
            dest = a.output/f'scene-{sid:03d}'
            dest.mkdir()
            results=[]
            for k in indices:
                # Reset legacy global RNG as well as the environment's seed, so
                # scene/candidate execution order cannot affect random setup.
                np.random.seed(int(s['reset_seed']))
                torch.manual_seed(int(s['reset_seed']))
                records=[]
                class Policy:
                    def set_env(self, env): self.t=0
                    def get_action(self, info):
                        value=actions[:,k,self.t].copy(); self.t+=1; return value
                class World(swm.World):
                    def reset(self, seed=None, options=None):
                        return super().reset(seed=[s['reset_seed']] if seed is None else seed,options=options)
                    def step(self):
                        e=self.envs.unwrapped.envs[0].unwrapped
                        if not records:
                            reset_canonical(e,qpos,qvel,gp,gq)
                            records.append(snapshot(e))
                        result=super().step()
                        item=snapshot(e)
                        item['pixels']=self.infos['pixels'][0,-1].copy()
                        records.append(item)
                        return result
                world=World('swm/OGBCube-v0',num_envs=1,image_shape=(224,224),max_episode_steps=100,
                    history_size=1,frame_skip=1,env_type='single',ob_type='states',multiview=False,
                    width=224,height=224,visualize_info=False,terminate_at_goal=True)
                try:
                    world.set_policy(Policy())
                    world.evaluate_from_dataset(dataset,episodes_idx=[s['episode']],start_steps=[s['start_step']],
                        goal_offset_steps=25,eval_budget=25,save_video=False,callables=[
                        {'method':'set_state','args':{'qpos':{'value':'qpos'},'qvel':{'value':'qvel'}}},
                        {'method':'set_target_pos','args':{'cube_id':{'value':0,'in_dataset':False},
                         'target_pos':{'value':'goal_privileged_block_0_pos'},'target_quat':{'value':'goal_privileged_block_0_quat'}}}])
                finally:
                    world.envs.close()
                assert len(records)==26
                arrays={key:np.stack([r[key] for r in records[1:]]) for key in records[1]}
                arrays.update({'initial_'+key:value for key,value in records[0].items()})
                arrays['actions']=actions[0,k].copy()
                arrays['goal_pos']=gp.copy()
                arrays['goal_quat']=gq.copy()
                assert arrays['pixels'].shape==(25,224,224,3) and arrays['pixels'].dtype==np.uint8
                assert arrays['proprio'].shape==(25,19)
                distance=np.linalg.norm(arrays['cube_pos']-gp,axis=-1)
                arrays['distance_m']=distance
                arrays['success']=distance<=.04
                path=dest/f'candidate-{k:03d}.npz'
                np.savez_compressed(path,**arrays)
                results.append(dict(index=k,name=cfg['candidates'][k],sha256=sha(path),
                    terminal_success=bool(arrays['success'][-1]),terminal_distance_m=float(distance[-1])))
            (dest/'result.json').write_text(json.dumps(dict(completed=True,scene=sid,
                row=row,action_sha256=sha(capture/'candidate_actions.npy'),candidates=results),indent=2))
            print('COMPLETE',sid,len(results),flush=True)
    (a.output/'result.json').write_text(json.dumps(dict(completed=True,scenes=ids,candidates=indices)))


if __name__=='__main__': main()
