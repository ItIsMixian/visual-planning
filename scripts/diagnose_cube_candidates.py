"""Fixed candidate interventions: predicted cost vs actual latent cost and physics."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import traceback


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--bank-dir', type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--prediction-batch-size',type=int,default=0)
    parser.add_argument('--record-first-success',action='store_true',help='Also encode first physical success endpoint; keep original25-step replay unchanged')
    for name in ['root', 'reference', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    root, ref, out = args.root.resolve(), args.reference.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    save = lambda name, value: (out/name).write_text(json.dumps(value, indent=2), encoding='utf-8')
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ['diagnose_cube_candidates.py', 'cube_model_adapter.py']:
        shutil.copy2(Path(__file__).with_name(name), out/name)
    os.environ.update(CUDA_VISIBLE_DEVICES='', MUJOCO_GL='egl', LIBGL_ALWAYS_SOFTWARE='1', EGL_PLATFORM='surfaceless')
    world = None
    try:
        import numpy as np
        import hdf5plugin
        import h5py
        import torch
        from torchvision.transforms import v2
        import stable_worldmodel as swm
        from cube_model_adapter import load_cube_model
        torch.set_num_threads(4); torch.manual_seed(42)
        assert importlib.metadata.version('stable-worldmodel') == '0.0.6'
        model, cfg = load_cube_model(root, save)
        read = lambda name: json.loads((ref/name).read_text())
        if args.bank_dir:
            frozen=json.loads((args.bank_dir/'config.json').read_text())
            if 'expected_replay_success_traces' not in frozen and frozen.get('bank_type') != 'native_cem_initial_v1':
                raise ValueError('Unrecognized candidate bank protocol')
            selected=frozen['scenes'];ids=frozen['scene_ids'];names=frozen['candidates']
            bank=np.load(args.bank_dir/'candidate_actions.npy',allow_pickle=False)
            scaler=frozen['scaler'];mean=np.array(scaler['mean']);scale=np.array(scaler['scale'])
            with h5py.File(args.dataset or root/'data/lewm/ogbench/cube_single_expert.h5') as f:
                initial_pixels=np.stack([f['pixels'][s['row']] for s in selected])
                goal_pixels=np.stack([f['pixels'][s['row']+25] for s in selected])
                goal_pos=np.stack([f['privileged_block_0_pos'][s['row']+25] for s in selected])
        else:
            scenes = read('scenes.json')
            ids = [s['scene'] for s in scenes if not s['success']] + [14,25]
            selected = [scenes[i] for i in ids]
            learned = np.asarray(read('actions.json'), dtype=np.float32)[:25,ids].transpose(1,0,2)
            scaler = read('scaler.json'); mean=np.array(scaler['mean']);scale=np.array(scaler['scale'])
            with h5py.File(root/'data/lewm/ogbench/cube_single_expert.h5') as f:
                expert=np.stack([f['action'][s['row']:s['row']+25] for s in selected]).astype(np.float32)
                initial_pixels=np.stack([f['pixels'][s['row']] for s in selected])
                goal_pixels=np.stack([f['pixels'][s['row']+25] for s in selected])
                goal_pos=np.stack([f['privileged_block_0_pos'][s['row']+25] for s in selected])
            motion_learned_grip_expert=learned.copy();motion_learned_grip_expert[:,:,4]=expert[:,:,4]
            motion_expert_grip_learned=expert.copy();motion_expert_grip_learned[:,:,4]=learned[:,:,4]
            names=['learned','expert','zero','learned_motion_expert_grip','expert_motion_learned_grip']
            bank=np.stack([learned,expert,np.zeros_like(learned),motion_learned_grip_expert,motion_expert_grip_learned],axis=1)
            assert bank.shape==(11,5,25,5) and np.isfinite(bank).all() and (abs(bank)<=1+1e-6).all()
        n,c=len(ids),len(names)
        assert bank.shape==(n,c,25,5) and np.isfinite(bank).all() and (abs(bank)<=1+1e-6).all()
        np.save(out/'candidate_actions.npy',bank)
        save('config.json',{'scene_ids':ids,'candidates':names,'horizons':[5,10,15,20,25],
            'record_first_success':args.record_first_success,
            'bank_sha256':digest(args.bank_dir/'candidate_actions.npy') if args.bank_dir else None,
            'bank_config_sha256':digest(args.bank_dir/'config.json') if args.bank_dir else None,
            'versions':{x:importlib.metadata.version(x) for x in ['torch','mujoco','ogbench','stable-worldmodel']}})
        transform=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225]),v2.Resize(224)])
        def prep(images): return transform(torch.from_numpy(np.array(images)).permute(0,3,1,2))
        def encode(images):
            with torch.inference_mode():
                return torch.cat([model.encode({'pixels':prep(images[i:i+16])[:,None]})['emb'][:,-1] for i in range(0,len(images),16)])
        with torch.inference_mode():
            init_emb=encode(initial_pixels); goal_emb=encode(goal_pixels)
            norm=torch.from_numpy(((bank-mean)/scale).reshape(n,c,5,25)).float()
            batch=args.prediction_batch_size or c
            assert batch>0
            chunks=[]
            for start in range(0,c,batch):
                end=min(start+batch,c);size=end-start
                info={'pixels':prep(initial_pixels)[:,None,None].expand(-1,size,-1,-1,-1,-1).clone(),
                      'goal':prep(goal_pixels)[:,None,None].expand(-1,size,-1,-1,-1,-1).clone()}
                chunks.append(model.rollout(info,norm[:,start:end],history_size=cfg['predictor']['num_frames'])['predicted_emb'])
            predicted=torch.cat(chunks,dim=1)
            assert predicted.shape[:3]==(n,c,6)
            torch.testing.assert_close(predicted[:,:,0],init_emb[:,None].expand(-1,c,-1))
            predicted=predicted[:,:,1:].detach().cpu()
            if args.bank_dir and frozen.get('bank_type') == 'native_cem_initial_v1':
                recomputed=((predicted[:,:,-1]-goal_emb[:,None])**2).sum(-1).numpy()
                np.testing.assert_allclose(recomputed,np.asarray(frozen['captured_costs']),rtol=2e-4,atol=.003)
        np.savez_compressed(out/'predicted_features.npz',predicted=predicted.numpy(),initial=init_emb.numpy(),goal=goal_emb.numpy())
        class InclusiveDataset(swm.data.HDF5Dataset):
            def load_chunk(self,episodes_idx,start,end):return super().load_chunk(episodes_idx,start,np.asarray(end)+1)
        dataset=(InclusiveDataset(args.dataset.stem,cache_dir=args.dataset.resolve().parent) if args.dataset
                 else InclusiveDataset('ogbench/cube_single_expert',cache_dir=root/'data/lewm'))
        all_records=[]; all_states=[];stop_records=[]
        for k,name in enumerate(names):
            trace=[]; successes=[]; sampled_pixels=[];stop_pixels=[None]*n;stop_info=[None]*n
            class Policy:
                def set_env(self,env):self.env=env;self.t=0
                def get_action(self,info):
                    a=bank[:,k,self.t].copy();self.t+=1;return a
            class World(swm.World):
                def reset(self,seed=None,options=None):return super().reset(seed=[s['reset_seed'] for s in selected] if seed is None else seed,options=options)
                def step(self):
                    r=super().step();successes.append(np.asarray(self.terminateds,dtype=bool).tolist())
                    per_step=[]
                    for j,w in enumerate(self.envs.unwrapped.envs):
                        e=w.unwrapped;ob=e.compute_ob_info();pos=ob['privileged/block_0_pos']
                        per_step.append({'scene':ids[j],'step':len(successes),'candidate':name,'cube_pos':pos.tolist(),
                            'distance_m':float(np.linalg.norm(pos-goal_pos[j])),'effector_pos':ob['proprio/effector_pos'].tolist(),
                            'effector_yaw':np.asarray(ob['proprio/effector_yaw']).tolist() if 'proprio/effector_yaw' in ob else None,
                            'gripper_joint_normalized':ob['proprio/gripper_opening'].tolist()})
                        if args.record_first_success and stop_info[j] is None and (per_step[-1]['distance_m']<=.04 or len(successes)==25):
                            stop_pixels[j]=self.infos['pixels'][j,-1].copy()
                            stop_info[j]=dict(per_step[-1])
                    trace.append(per_step)
                    if len(successes)%5==0:sampled_pixels.append(self.infos['pixels'][:,-1].copy())
                    return r
            world=World('swm/OGBCube-v0',num_envs=n,image_shape=(224,224),max_episode_steps=100,history_size=1,frame_skip=1,
                env_type='single',ob_type='states',multiview=False,width=224,height=224,visualize_info=False,terminate_at_goal=True)
            world.set_policy(Policy())
            world.evaluate_from_dataset(dataset,episodes_idx=[s['episode'] for s in selected],start_steps=[s['start_step'] for s in selected],
                goal_offset_steps=25,eval_budget=25,save_video=False,callables=[
                {'method':'set_state','args':{'qpos':{'value':'qpos'},'qvel':{'value':'qvel'}}},
                {'method':'set_target_pos','args':{'cube_id':{'value':0,'in_dataset':False},'target_pos':{'value':'goal_privileged_block_0_pos'},'target_quat':{'value':'goal_privileged_block_0_quat'}}}])
            if k==0 and not args.bank_dir:assert np.array_equal(np.asarray(successes),np.asarray(read('success_trace.json'))[:25,ids])
            if args.bank_dir and 'expected_replay_success_traces' in frozen and k < 6:
                assert np.array_equal(np.asarray(successes),np.asarray(frozen['expected_replay_success_traces'][k])), 'Replay success trace changed'
            assert len(trace)==25 and len(sampled_pixels)==5
            world.envs.close();world=None
            pixels=np.stack(sampled_pixels).transpose(1,0,2,3,4)
            actual=encode(pixels.reshape(-1,224,224,3)).reshape(n,5,-1)
            if args.record_first_success:
                assert all(x is not None for x in stop_info)
                stopped=encode(np.stack(stop_pixels))
                for j,i in enumerate(ids):
                    stop_records.append(dict(scene=i,candidate=name,stopping_step=stop_info[j]['step'],
                        actual_distance_m=stop_info[j]['distance_m'],actual_goal_cost=float(((stopped[j]-goal_emb[j])**2).sum()),
                        observation_sha256=hashlib.sha256(stop_pixels[j].tobytes()).hexdigest(),
                        definition='First step1..25 with cube position distance<=.04, otherwise25; actual and physical endpoints aligned'))
                save('first_success_measurements.json',stop_records)
            np.savez_compressed(out/f'{name}_actual.npz',pixels=pixels,features=actual.numpy())
            for j,i in enumerate(ids):
                for h in range(5):
                    step=(h+1)*5;actual_emb=actual[j,h];pred=predicted[j,k,h]
                    all_records.append({'scene':i,'candidate':name,'step':step,
                        'predicted_goal_cost':float(((pred-goal_emb[j])**2).sum()),
                        'actual_goal_cost':float(((actual_emb-goal_emb[j])**2).sum()),
                        'prediction_error':float(((pred-actual_emb)**2).sum()),
                        'persistence_error':float(((init_emb[j]-actual_emb)**2).sum()),
                        'actual_distance_m':trace[step-1][j]['distance_m'],
                        'endpoint_success':bool(trace[step-1][j]['distance_m']<=.04),
                        'success_by_step':bool(np.any(np.asarray(successes)[:step,j]))})
            all_states.extend(trace)
            save('measurements.json',all_records);save('physical_states.json',all_states)
            print('CANDIDATE COMPLETE',name,'successes',np.any(successes,axis=0).sum(),flush=True)
        save('result.json',{'completed':True,'learned_success_trace_match':True if not args.bank_dir else None,'predicted_initial_feature_match':True,
            'scene_count':n,'candidate_count':c,'measurement_count':len(all_records)})
    except BaseException:
        save('failure.json',{'traceback':traceback.format_exc()});raise
    finally:
        if world is not None:world.envs.close()


if __name__=='__main__':main()
