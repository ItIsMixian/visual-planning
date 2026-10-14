"""Fixed-candidate P/T/E diagnosis for official LeWM PushT and TwoRoom.

Preparation freezes selected scenes and normalizers before model outcomes.
Replay uses task-specific native success, not Cube's four-centimetre threshold.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def physical(task, state, goal):
    if task == 'pusht':
        from visual_planning.pusht_replay import pusht_state_errors
        errors = pusht_state_errors(state, goal)
        errors['joint_position'] = float(np.linalg.norm(state[:4] - goal[:4]))
        errors['success'] = errors['joint_position'] < 20 and errors['block_angle'] < np.pi / 9
        # Dimensionless maximum constraint violation; success iff < 1.
        errors['physical_cost'] = max(errors['joint_position']/20, errors['block_angle']/(np.pi/9))
        return errors
    distance = float(np.linalg.norm(state[:2] - goal[:2]))
    return dict(success=distance < 16, agent_position=distance, physical_cost=distance/16)


class Replay:
    def __init__(self, task, data):
        import gymnasium as gym
        import stable_worldmodel  # noqa
        self.task, self.data = task, data
        self.env = gym.make('swm/PushT-v1' if task == 'pusht' else 'swm/TwoRoom-v1', render_mode='rgb_array')
        self.key = 'state' if task == 'pusht' else 'proprio'

    def reset(self, row):
        from visual_planning.pusht_replay import canonical_reset_seed, canonicalize_unrecorded_dynamics
        f = self.data
        seed, _ = canonical_reset_seed(int(f['seed'][row]) if 'seed' in f else None,
                                       protocol_seed=3072, source_row=row)
        columns = [k for k in f if k.startswith('variation.')]
        options = {'variation': [k[10:] for k in columns],
                   'variation_values': {k[10:]: np.asarray(f[k][row]).tolist() for k in columns}} if columns else {}
        self.env.reset(seed=seed, options=options)
        u = self.env.unwrapped
        state = np.asarray(f[self.key][row]).copy()
        self.goal = np.asarray(f[self.key][row+25]).copy()
        u._set_state(state.copy())
        if self.task == 'pusht':
            canonicalize_unrecorded_dynamics(u, state)
            u.latest_action = None
        u._set_goal_state(self.goal.copy())
        return np.asarray(self.env.render()).copy()

    def state(self):
        u = self.env.unwrapped
        return np.asarray(u._get_obs() if self.task == 'pusht' else u._get_info()['proprio']).copy()

    def run(self, row, actions):
        initial = self.reset(row)
        states, pixels = [], []
        for t, action in enumerate(actions):
            self.env.step(action)
            states.append(self.state())
            if (t+1) % 5 == 0:
                pixels.append(np.asarray(self.env.render()).copy())
        return initial, np.stack(states), np.stack(pixels)


def prepare(args, f, out):
    from sklearn.preprocessing import StandardScaler
    offset, first = np.unique(f['ep_offset'][:], return_index=True)
    lengths = f['ep_len'][:][first]
    eligible = np.flatnonzero(lengths > 25)
    rng = np.random.default_rng(20261012)
    chosen = rng.choice(eligible, size=min(300, len(eligible)), replace=False)
    replay = Replay(args.task, f)
    scenes, excluded, checks = [], [], []
    for i, ep in enumerate(chosen):
        row = int(offset[ep] + rng.integers(0, int(lengths[ep])-25))
        key = replay.key
        state, goal = np.asarray(f[key][row]), np.asarray(f[key][row+25])
        item = dict(scene=i, episode=int(ep), row=row, initial=physical(args.task,state,goal))
        (excluded if item['initial']['success'] else scenes).append(item)
        if i < 8:
            actions = np.asarray(f['action'][row:row+25], dtype=np.float32)
            a, s, p = replay.run(row, actions)
            replay.run(row, np.zeros_like(actions))
            b, s2, p2 = replay.run(row, actions)
            np.testing.assert_allclose(s, s2, rtol=0, atol=1e-7)
            np.testing.assert_array_equal(p, p2)
            mae = float(np.abs(a.astype(float)-f['pixels'][row]).mean())
            checks.append(dict(row=row, initial_pixel_mae=mae, aba_state_max=float(abs(s-s2).max())))
            # TwoRoom records sufficient state; a geometry/render mismatch blocks diagnosis.
            if args.task == 'tworooms':
                assert mae < .01, ('TwoRoom geometry mismatch', row, mae)
    actions = f['action'][:]
    valid = np.isfinite(actions).all(axis=1)
    scaler = StandardScaler().fit(actions[valid])
    cfg = dict(task=args.task, dataset=str(args.dataset), dataset_bytes=args.dataset.stat().st_size,
        sample_seed=20261012, sampled_episodes=len(chosen), scenes=scenes, excluded_initial_success=excluded,
        action_mean=scaler.mean_.tolist(), action_scale=scaler.scale_.tolist(), scaler_fit_count=int(valid.sum()),
        scene_rule='300 uniform unique episodes; uniform eligible row; goal=row+25; exclude native initial success',
        horizon=25, score_steps=[5,10,15,20,25], history=3, initial_history=1,
        candidates='2 uniform candidates per each of 30 CEM rounds + final mean + zero; no expert',
        cem=dict(seed=42,samples=300,iterations=30,topk=30,action_block=5), sampling_seed_base=20261015,
        action_bounds='project raw actions to [-1,1] before CEM scoring and elite update',
        images='recorded initial and goal; actual rendered future; reset discrepancy separately measured',
        reset='PushT zero completion of unrecorded velocities; TwoRoom recorded proprio; source variations if available',
        success='PushT norm(agentXY+blockXY residual)<20 and wrapped block angle<pi/9; TwoRoom position norm<16',
        statistics='four mutually exclusive groups; scene bootstrap 10000 draws seed42; paired P/T/E differences; reverse cases separate',
        train_isolation='not guaranteed; official source dataset diagnostic, not held-out generalization',
        frozen_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        adapter_sha256=sha(Path(__file__)), reset_checks=checks,
        versions={k:importlib.metadata.version(k) for k in ['torch','stable-worldmodel','numpy','gymnasium']})
    write(out/'protocol.json',cfg);write(out/'freeze.json',dict(sha256=sha(out/'protocol.json')))
    replay.env.close()
    print('FROZEN',args.task,len(scenes),sha(out/'protocol.json'),flush=True)


def audit_reset(args,f,out):
    cfg=json.loads(args.protocol.read_text());replay=Replay(args.task,f);rows=[]
    for scene in cfg['scenes']:
        image=replay.reset(scene['row']);state=replay.state();expected=np.asarray(f[replay.key][scene['row']])
        delta=float(np.max(abs(state-expected)));mae=float(np.abs(image.astype(float)-f['pixels'][scene['row']]).mean())
        rows.append(dict(scene=scene['scene'],row=scene['row'],state_max_abs=delta,pixel_mae=mae))
    passed=all(r['state_max_abs']<1e-6 and (args.task!='tworooms' or r['pixel_mae']<.01) for r in rows)
    write(out/'result.json',dict(completed=True,passed=passed,task=args.task,scenes=len(rows),rows=rows,
        protocol_sha256=sha(args.protocol),scope='All retained initial states; PushT image rasterization differences measured, hidden velocity remains canonical zero completion'))
    replay.env.close();print('RESET AUDIT',args.task,len(rows),passed,max(r['pixel_mae'] for r in rows),flush=True)
    if not passed:raise RuntimeError('Reset audit failed; do not discard scenes or modify the frozen protocol')


def diagnose(args, f, out):
    import torch
    import stable_worldmodel as swm
    from gymnasium.spaces import Box
    from torchvision.transforms import v2
    from cube_model_adapter import load_lewm_model
    from capture_cube_cem import sampling_indices
    from eval_cube_cpu import ProjectedActionCost, check_boundary_contract
    from probe_cube_teacher_forcing import forecast
    cfg=json.loads(args.protocol.read_text())
    from visual_planning.protocol_integrity import verify_protocol_file
    verify_protocol_file(args.protocol)
    assert cfg['task']==args.task and args.dataset.stat().st_size==cfg['dataset_bytes']
    write(out/'protocol_identity.json',dict(sha256=sha(args.protocol),shard=args.shard,shards=args.shards))
    write(out/'boundary_contract.json',check_boundary_contract(swm))
    model,mcfg=load_lewm_model(args.root,lambda n,v:write(out/n,v),args.task)
    transform=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize([.485,.456,.406],[.229,.224,.225]),v2.Resize(224)])
    def encode(pixels):
        images=transform(torch.from_numpy(pixels).permute(0,3,1,2))
        return model.encode({'pixels':images[:,None]})['emb'][:,-1]
    mean,scale=np.asarray(cfg['action_mean']),np.asarray(cfg['action_scale'])
    replay=Replay(args.task,f)
    scenes=cfg['scenes'][args.shard::args.shards]
    if args.scene_ids is not None:
        requested=set(map(int,args.scene_ids.split(',')))
        assert requested <= {s['scene'] for s in cfg['scenes']}
        scenes=[s for s in cfg['scenes'] if s['scene'] in requested]
    if args.limit:scenes=scenes[:args.limit]
    with torch.inference_mode():
        for scene in scenes:
            started=time.monotonic();row=scene['row'];sid=scene['scene'];dest=out/f'scene-{sid:03d}';dest.mkdir()
            initial,goal=encode(np.stack([f['pixels'][row],f['pixels'][row+25]]))
            info={'pixels':transform(torch.from_numpy(f['pixels'][row]).permute(2,0,1))[None,None]}
            indices=sampling_indices(sid);kept=[];captured=[]
            class Cost:
                def get_cost(self,info,actions):
                    z=model.rollout(info,actions,history_size=mcfg['predictor']['num_frames'])['predicted_emb']
                    return ((z[:,:,-1]-goal)**2).sum(-1)
            base=Cost()
            class Observe:
                def get_cost(self,info,actions):
                    c=base.get_cost(info,actions);i=len(kept)
                    kept.append(actions[0,indices[i]].cpu().numpy().copy());captured.extend(c[0,indices[i]].tolist())
                    return c
            prior=None
            if args.prior_bank:
                paths=list(args.prior_bank.glob(f'node-*/worker-*/scene-{sid:03d}/actions.npy'))
                assert len(paths)==1,('Expected one frozen candidate bank',sid,paths)
                prior=paths[0].parent;meta=json.loads((prior/'bank.json').read_text())
                assert sha(paths[0])==meta['sha256']
                raw=np.load(paths[0],allow_pickle=False);captured=meta['captured_costs']
                assert indices==meta['indices'] and raw.shape==(62,25,2)
            else:
                solver=swm.solver.CEMSolver(model=ProjectedActionCost(Observe(),mean,scale,-np.ones(2),np.ones(2),5),batch_size=1,num_samples=300,n_steps=30,topk=30,seed=42,device='cpu')
                solver.configure(action_space=Box(-1.,1.,(1,2)),n_envs=1,config=swm.PlanConfig(horizon=5,receding_horizon=5,action_block=5))
                final=solver.solve(info)['actions'][0].numpy()
                raw=np.concatenate([np.concatenate(kept),final[None]]).reshape(61,25,2)*scale+mean
                assert abs(raw).max()<1.00001
                raw=np.concatenate([np.clip(raw,-1,1),np.zeros((1,25,2))]).astype(np.float32)
            np.save(dest/'actions.npy',raw)  # candidate bank frozen before any physical outcome
            write(dest/'bank.json',dict(sha256=sha(dest/'actions.npy'),indices=indices,captured_costs=captured,
                prior_bank=str(prior) if prior else None,reset_helper_sha256=sha(Path(__file__).resolve().parents[1]/'src/visual_planning/pusht_replay.py')))
            actual=[];states=[];frames=[]
            for actions in raw:
                _,s,pixels=replay.run(row,actions);states.append(s);frames.append(pixels);actual.append(encode(pixels))
            actual=torch.stack(actual);states=np.stack(states)
            action=torch.from_numpy(((raw-mean)/scale).reshape(62,5,10)).float()
            init=initial[None].expand(62,-1)
            pred=forecast(model,init,actual,action,3,False)
            if prior:
                with np.load(prior/'features.npz',allow_pickle=False) as old:
                    np.testing.assert_allclose(pred.numpy(),old['P'],rtol=2e-4,atol=2e-4)
                    np.testing.assert_array_equal(raw,np.load(prior/'actions.npy',allow_pickle=False))
            teacher=forecast(model,init,actual,action,3,True)
            torch.testing.assert_close(pred[:,0],teacher[:,0],rtol=0,atol=0)
            costs={k:((z-goal)**2).sum(-1).numpy() for k,z in [('P',pred),('T',teacher),('E',actual)]}
            np.testing.assert_allclose(costs['P'][:60,-1],captured,rtol=2e-4,atol=.003)
            expanded={k:v[:,None].expand(-1,62,-1,-1,-1,-1).clone() for k,v in info.items()}
            native=base.get_cost(expanded,action[None])[0].numpy()
            np.testing.assert_allclose(native,costs['P'][:,-1],rtol=2e-4,atol=.003)
            goal_state=np.asarray(f[replay.key][row+25])
            np.savez_compressed(dest/'replay_pixels.npz',pixels=np.stack(frames))
            np.savez_compressed(dest/'features.npz',initial=initial.numpy(),goal=goal.numpy(),goal_state=goal_state,P=pred.numpy(),T=teacher.numpy(),E=actual.numpy(),states=states,**{k+'_cost':v for k,v in costs.items()})
            measures=[[physical(args.task,s,goal_state) for s in trajectory] for trajectory in states]
            success=np.array([m[-1]['success'] for m in measures]);selected={k:int(v[:,-1].argmin()) for k,v in costs.items()}
            write(dest/'result.json',dict(completed=True,scene=sid,row=row,selected=selected,selected_success={k:bool(success[v]) for k,v in selected.items()},coverage=bool(success.any()),physical=measures,seconds=time.monotonic()-started,first_step_equal=True,native_rollout_equal=True))
            print('SCENE',args.task,sid,{k:bool(success[v]) for k,v in selected.items()},round(time.monotonic()-started,1),flush=True)
    replay.env.close();write(out/'result.json',dict(completed=True,scenes=len(scenes)))


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ['root','dataset','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=['pusht','tworooms'],required=True)
    p.add_argument('--prepare',action='store_true');p.add_argument('--protocol',type=Path)
    p.add_argument('--audit-reset',action='store_true')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--limit',type=int)
    p.add_argument('--scene-ids',help='Explicit missing scene IDs for a new recovery output directory')
    p.add_argument('--prior-bank',type=Path,help='Reuse exact frozen actions and verify unchanged P during implementation repair')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES='',SDL_VIDEODRIVER='dummy',SDL_AUDIODRIVER='dummy')
    import torch,h5py,hdf5plugin
    torch.set_num_threads(4);torch.manual_seed(42)
    try:
        with h5py.File(a.dataset) as f:
            (prepare if a.prepare else audit_reset if a.audit_reset else diagnose)(a,f,a.output)
    except Exception:
        (a.output/'failure.txt').write_text(__import__('traceback').format_exc());raise


if __name__=='__main__':main()
