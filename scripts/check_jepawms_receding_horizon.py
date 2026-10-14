"""Small fixed-bank receding-horizon integration check, not a benchmark."""
import argparse,json,os,sys,time,hashlib,importlib.util
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(a.config.read_text());path=lambda k:a.root/cfg[k]
    os.environ.update(CUDA_VISIBLE_DEVICES='',JEPAWM_DINOV2_REPO=str(path('encoder_repo')))
    import torch,h5py,hdf5plugin
    torch.hub.set_dir(str(path('torch_hub_dir')));sys.path.insert(0,str(path('adapter_dir')));sys.path.insert(0,str(path('helpers')))
    from jepawms_model_adapter import JepaAdapter
    spec=importlib.util.spec_from_file_location('shared_replay',path('replay_source'));module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model=JepaAdapter(path('source'),path('weights'),path('training_data'),'inference.pt')
    protocol=json.loads(path('protocol').read_text());scenes={s['scene']:s for s in protocol['scenes']};results=[]
    with h5py.File(path('dataset')) as f:
        replay=module.Replay('pusht',f)
        try:
            for sid in cfg['scene_ids']:
                row=scenes[sid]['row'];folder=next(path('bank').glob(f'worker-*/scene-{sid:03d}'));actions=np.load(folder/'actions.npy');indices=np.array(cfg['candidate_indices']);raw=actions[indices];assert raw.shape==(16,25,2) and np.isfinite(raw).all() and abs(raw).max()<=1.000001
                initial=replay.reset(row);current=f['pixels'][row];prop=f['proprio'][row];goal=f['pixels'][row+25];steps=[];frames=[initial];start=time.monotonic()
                for replan in range(cfg['replans']):
                    x=torch.as_tensor(current).permute(2,0,1)[None,None];g=torch.as_tensor(goal).permute(2,0,1)[None,None];q=torch.as_tensor(prop,dtype=torch.float32)[None,None]
                    info={'pixels':x[:,None].expand(1,16,*x.shape[1:]),'goal':g[:,None].expand(1,16,*g.shape[1:]),'proprio':q[:,None].expand(1,16,*q.shape[1:])}
                    norm=model.wm.preprocessor.normalize_actions(torch.from_numpy(raw)).reshape(1,16,5,10)
                    costs=model.native.get_cost(info,norm).numpy()[0];assert costs.shape==(16,) and np.isfinite(costs).all();chosen=int(costs.argmin())
                    for action in raw[chosen,:5]:
                        replay.env.step(action);state=replay.state();assert np.isfinite(state).all()
                    current=np.asarray(replay.env.render()).copy();prop=state[[0,1,5,6]];frames.append(current)
                    steps.append({'replan':replan,'physical_step':5*(replan+1),'candidate':int(indices[chosen]),'cost':float(costs[chosen]),'state':state.tolist(),'physical':module.physical('pusht',state,replay.goal)})
                np.savez_compressed(a.output/f'scene-{sid:03d}-frames.npz',pixels=np.stack(frames),goal=goal)
                results.append({'scene':sid,'row':row,'steps':steps,'seconds':time.monotonic()-start,'action_sha256':hashlib.sha256((folder/'actions.npy').read_bytes()).hexdigest()});print('INTEGRATION',sid,'three_replans_executed',flush=True)
        finally:replay.env.close()
    (a.output/'result.json').write_text(json.dumps({'completed':True,'scope':cfg['scope'],'configuration':cfg,'model':model.provenance,'results':results,'interpretation':'Only integration evidence.16 frozen-bank sequences reused at each replan; not full CEM, not a standard success-rate evaluation, and not merged with fixed-bank diagnostic statistics.'},indent=2))
if __name__=='__main__':main()
