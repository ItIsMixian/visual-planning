"""Observe unmodified native SWM CEM; freeze actions before physical outcomes."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time


def sampling_indices(scene):
    import numpy as np
    rng=np.random.default_rng(20261015+scene)
    return [rng.choice(300,size=2,replace=False).tolist() for _ in range(30)]


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ['root','reference','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--scene',type=int,required=True)
    p.add_argument('--dataset',type=Path)
    p.add_argument('--exclude-expert',action='store_true')
    p.add_argument('--candidate-mode',choices=['mixed','final'],default='mixed')
    p.add_argument('--prior-capture',type=Path)
    a=p.parse_args()
    if a.candidate_mode=='final' and a.prior_capture is None:
        p.error('Final-round comparison requires the prior capture for search identity checks')
    out=a.output;out.mkdir(parents=True,exist_ok=False);start=time.time()
    save=lambda name,obj:(out/name).write_text(json.dumps(obj,indent=2))
    os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='egl',LIBGL_ALWAYS_SOFTWARE='1',EGL_PLATFORM='surfaceless')
    import numpy as np
    import hdf5plugin
    import h5py
    import torch
    import stable_worldmodel as swm
    from gymnasium.spaces import Box
    from torchvision.transforms import v2
    from cube_model_adapter import load_cube_model
    from eval_cube_cpu import ProjectedActionCost,check_boundary_contract
    assert importlib.metadata.version('stable-worldmodel')=='0.0.6'
    torch.set_num_threads(4);torch.manual_seed(42)
    save('boundary_tests.json',check_boundary_contract(swm))
    source=None
    for f in sorted(a.reference.glob('batch-*/config.json')):
        c=json.loads(f.read_text())
        if a.scene in c['scene_ids']:
            source=f;scene=c['scenes'][c['scene_ids'].index(a.scene)];scaler=c['scaler'];break
    assert source is not None
    mean=np.array(scaler['mean']);scale=np.array(scaler['scale'])
    with h5py.File(a.dataset or a.root/'data/lewm/ogbench/cube_single_expert.h5') as f:
        pixels=np.stack([f['pixels'][scene['row']],f['pixels'][scene['row']+25]])
        expert=f['action'][scene['row']:scene['row']+25].astype(np.float32)
    transform=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225]),v2.Resize(224)])
    images=transform(torch.from_numpy(pixels).permute(0,3,1,2))
    info={'pixels':images[:1,None],'goal':images[1:,None]}
    model,cfg=load_cube_model(a.root,save)
    indices=sampling_indices(a.scene);kept=[];cost_history=[];sample_cost=[];last_population=[]
    class Cost:
        def get_cost(self,info,actions):
            pred=model.rollout(info,actions,history_size=cfg['predictor']['num_frames'])['predicted_emb']
            target=model.encode({'pixels':info['goal'][:,0]})['emb'][:,-1]
            cost=((pred[:,:,-1]-target[:,None])**2).sum(-1)
            assert torch.isfinite(cost).all()
            return cost
    base=Cost()
    class Observer:
        def get_cost(self,info,actions):
            cost=base.get_cost(info,actions);iteration=len(cost_history)
            kept.append(actions[0,indices[iteration]].cpu().numpy().copy())
            sample_cost.extend(cost[0,indices[iteration]].cpu().tolist())
            cost_history.append(cost[0].cpu().numpy().copy())
            if iteration==29:last_population.append(actions[0].cpu().numpy().copy())
            return cost
    wrapped=ProjectedActionCost(Observer(),mean,scale,-np.ones(5),np.ones(5),5)
    solver=swm.solver.CEMSolver(model=wrapped,batch_size=1,num_samples=300,n_steps=30,topk=30,seed=42,device='cpu')
    solver.configure(action_space=Box(-1.,1.,(1,5)),n_envs=1,config=swm.PlanConfig(horizon=5,receding_horizon=5,action_block=5))
    with torch.inference_mode():
        final=solver.solve(info)['actions'][0].cpu().numpy()
        selected=np.concatenate([np.concatenate(kept),final[None]],axis=0) if a.candidate_mode=='mixed' else last_population[0]
        count=len(selected)
        raw=selected.reshape(count,25,5)*scale+mean
        assert np.max(abs(raw))<=1+1e-6
        raw=np.clip(raw,-1,1).astype(np.float32)
        if a.candidate_mode=='mixed':
            raw=np.concatenate([raw,np.zeros((1,25,5),np.float32)]+([] if a.exclude_expert else [expert[None]]))
        count=len(raw)
        norm=torch.from_numpy(((raw-mean)/scale).reshape(1,count,5,25)).float()
        expanded={k:v[:,None].expand(-1,count,-1,-1,-1,-1).clone() for k,v in info.items()}
        costs=base.get_cost(expanded,norm)[0].tolist()
        np.testing.assert_allclose(costs[:60] if a.candidate_mode=='mixed' else costs,
            sample_cost if a.candidate_mode=='mixed' else cost_history[-1],rtol=2e-4,atol=.003)
    prior_check=None
    if a.prior_capture:
        old=json.loads((a.prior_capture/'config.json').read_text())
        assert old['scene_ids']==[a.scene] and old['scenes']==[scene] and old['scaler']==scaler
        with np.load(a.prior_capture/'search_costs.npz') as z:
            np.testing.assert_array_equal(z['indices'],indices)
            np.testing.assert_allclose(np.stack(cost_history),z['costs'],rtol=2e-4,atol=.003)
        old_actions=np.load(a.prior_capture/'candidate_actions.npy',allow_pickle=False)[0]
        reconstructed=(np.concatenate(kept).reshape(60,25,5)*scale+mean).clip(-1,1).astype(np.float32)
        np.testing.assert_allclose(reconstructed,old_actions[:60],rtol=0,atol=1e-6)
        if a.candidate_mode=='final':np.testing.assert_allclose(raw[indices[-1]],old_actions[58:60],rtol=0,atol=1e-6)
        prior_check={name:hashlib.sha256((a.prior_capture/name).read_bytes()).hexdigest()
                     for name in ['config.json','candidate_actions.npy','search_costs.npz']}
    names=([f'cem_{t:02d}_{j}' for t in range(30) for j in range(2)]+['cem_final','zero','expert']
           if a.candidate_mode=='mixed' else [f'final_{j:03d}' for j in range(300)])
    if a.candidate_mode=='mixed' and a.exclude_expert:names=names[:-1]
    np.save(out/'candidate_actions.npy',raw[None]);np.savez_compressed(out/'search_costs.npz',costs=np.stack(cost_history),indices=np.array(indices))
    for name in ['capture_cube_cem.py','cube_model_adapter.py','eval_cube_cpu.py']:shutil.copy2(Path(__file__).with_name(name),out/name)
    save('config.json',dict(bank_type='native_cem_initial_v1',scene_ids=[a.scene],scenes=[scene],scaler=scaler,candidates=names,
        captured_costs=[costs],sampling_indices=indices,candidate_mode=a.candidate_mode,prior_capture_verified=prior_check,
        selection=('2 uniform samples per iteration plus mean/zero; expert excluded' if a.exclude_expert else '2 uniform samples per iteration plus mean/zero/expert') if a.candidate_mode=='mixed' else 'All 300 final-iteration candidates in native index order; no expert, zero, or mean appended',
        cem_seed=42,sampling_seed=20261015+a.scene,n_steps=30,num_samples=300,topk=30,horizon=5,action_block=5,
        reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),seconds=time.time()-start))
    save('result.json',dict(completed=True,candidate_count=count,seconds=time.time()-start))
    print('CAPTURE COMPLETE',a.scene,time.time()-start,flush=True)

if __name__=='__main__':main()
