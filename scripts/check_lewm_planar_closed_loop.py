"""Three preselected CPU closed-loop checks; LeWM or native C-JEPA adapter."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from diagnose_lewm_planar import Replay,physical,write


def main():
    p=argparse.ArgumentParser(__doc__)
    for n in ['root','protocol','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--model',choices=['lewm','cjepa'],default='lewm')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES='',SDL_VIDEODRIVER='dummy',SDL_AUDIODRIVER='dummy')
    import torch,h5py,hdf5plugin,stable_worldmodel as swm
    from torchvision.transforms import v2
    from gymnasium.spaces import Box
    from cube_model_adapter import load_lewm_model
    from eval_cube_cpu import ProjectedActionCost
    from probe_cube_teacher_forcing import forecast
    torch.set_num_threads(4);torch.manual_seed(42)
    cfg=json.loads(a.protocol.read_text())
    if a.model=='lewm':model,mcfg=load_lewm_model(a.root,lambda n,v:write(a.output/n,v),cfg['task'])
    else:
        from cjepa_model_adapter import load_cjepa,planning_info
        from diagnose_cjepa_shared_bank import clear_cache,native_cost,forecast as slot_forecast
        model=load_cjepa(a.root,lambda n,v:write(a.output/n,v));assert cfg['task']=='pusht'
    size=224 if a.model=='lewm' else 196
    transform=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize([.485,.456,.406],[.229,.224,.225]),v2.Resize(size),v2.CenterCrop(size)])
    mean,scale=np.asarray(cfg['action_mean']),np.asarray(cfg['action_scale']);results=[]
    with h5py.File(cfg['dataset']) as f,torch.inference_mode():
        if a.model=='cjepa':
            from sklearn.preprocessing import StandardScaler
            prop=StandardScaler().fit(f['proprio'][:])
        replay=Replay(cfg['task'],f)
        for scene in cfg['scenes'][:3]:
            row=scene['row'];replay.reset(row);goal_state=replay.goal.copy()
            expert=np.asarray(f['action'][row:row+25],dtype=np.float32)
            _,states,frames=replay.run(row,expert)
            images=np.concatenate([np.asarray(f['pixels'][row])[None],frames])
            action=torch.from_numpy(((expert-mean)/scale).reshape(1,5,10)).float()
            if a.model=='lewm':
                z=model.encode({'pixels':transform(torch.from_numpy(images).permute(0,3,1,2))[:,None]})['emb'][:,-1]
                predicted=forecast(model,z[:1],z[None,1:],action,3,False)
                actual=z[None,1:]
                repeated=forecast(model,z[:1].expand(2,-1),actual.expand(2,-1,-1),action.expand(2,-1,-1),3,False)
                torch.testing.assert_close(repeated[0],predicted[0],rtol=2e-4,atol=2e-4)
                quality=dict(prediction_mse=((predicted-actual)**2).mean(-1)[0].tolist(),
                             static_mse=((z[:1,None]-actual)**2).mean(-1)[0].tolist(),batch_single_equal=True)
            else:
                pair=transform(torch.from_numpy(np.stack([f['pixels'][row],f['pixels'][row+25]])).permute(0,3,1,2))
                pp=torch.from_numpy(prop.transform(np.stack([f['proprio'][row],f['proprio'][row+25]]))).float()
                clear_cache(model);torch.manual_seed(42);native=planning_info(pair,pp,action,scene['scene'],row)
                model.get_cost(native,action[None]);predicted=native['predicted_embedding'][0,:,1:,:-1]
                initial=native['embed'][0,:,0,:-1]
                st=states[4::5];raw_prop=np.concatenate([st[:,:2],st[:,5:7]],axis=-1)
                actual=model.encode({'pixels':transform(torch.from_numpy(frames).permute(0,3,1,2))[None],
                    'proprio':torch.from_numpy(prop.transform(raw_prop)).float()[None],
                    'prev_slot':native['prev_slot'].clone()},proprio_key='proprio')['embed']
                free=slot_forecast(model,initial,actual,action,False)
                torch.testing.assert_close(free,predicted,rtol=2e-4,atol=2e-4)
                quality=dict(prediction_mse=[float(native_cost(model,predicted[:,t:t+1],actual[0,t])) for t in range(5)],
                             static_mse=[float(native_cost(model,initial[:,None],actual[0,t])) for t in range(5)],native_rollout_equal=True)
            replay.reset(row)
            if a.model=='lewm':goal=model.encode({'pixels':transform(torch.from_numpy(f['pixels'][row+25]).permute(2,0,1))[None,None]})['emb'][0,-1]
            class Cost:
                def get_cost(self,info,actions):
                    if a.model=='cjepa':return model.get_cost(info,actions)
                    z=model.rollout(info,actions,history_size=3)['predicted_emb']
                    return ((z[:,:,-1]-goal)**2).sum(-1)
            solver=swm.solver.CEMSolver(model=ProjectedActionCost(Cost(),mean,scale,-np.ones(2),np.ones(2),5),batch_size=1,num_samples=300,n_steps=30,topk=30,seed=42,device='cpu')
            solver.configure(action_space=Box(-1.,1.,(1,2)),n_envs=1,config=swm.PlanConfig(horizon=5,receding_horizon=5,action_block=5))
            trace=[];success=False
            for replan in range(2):
                pixels=f['pixels'][row] if replan==0 else np.asarray(replay.env.render())
                if a.model=='lewm':info={'pixels':transform(torch.from_numpy(pixels).permute(2,0,1))[None,None]}
                else:
                    clear_cache(model)
                    st=replay.state();start_prop=np.concatenate([st[:2],st[5:7]])
                    pair=transform(torch.from_numpy(np.stack([pixels,f['pixels'][row+25]])).permute(0,3,1,2))
                    pp=torch.from_numpy(prop.transform(np.stack([start_prop,f['proprio'][row+25]]))).float()
                    info={k:v[:,0] for k,v in planning_info(pair,pp,action,scene['scene'],row+len(trace)).items()}
                plan=solver.solve(info)['actions'][0].numpy().reshape(25,2)*scale+mean
                for executed_action in plan:
                    replay.env.step(np.clip(executed_action,-1,1).astype(np.float32));m=physical(cfg['task'],replay.state(),goal_state);trace.append(m)
                    if m['success']:success=True;break
                if success:break
            results.append(dict(scene=scene['scene'],success=success,steps=len(trace),trace=trace,expert_prediction=quality))
            write(a.output/'progress.json',results);print(cfg['task'],scene['scene'],success,len(trace),flush=True)
        replay.env.close()
    write(a.output/'result.json',dict(completed=True,model=a.model,scope='three fixed diagnostic scenes, projected actions; not official success-rate reproduction',scenes=results))


if __name__=='__main__':main()
