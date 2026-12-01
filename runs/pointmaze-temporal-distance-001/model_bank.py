"""Generate the PushT-protocol bank with the frozen native PointMaze checkpoint."""
import argparse,contextlib,hashlib,io,json,os,time
from pathlib import Path
import numpy as np
import torch
from torchvision.transforms import v2
import stable_worldmodel as swm
from gymnasium.spaces import Box
from eval_cube_cpu import ProjectedActionCost
from capture_cube_cem import sampling_indices

root=Path(__file__).resolve().parent
def read(name):return json.loads((root/name).read_text(encoding='utf-8-sig'))
def save(name,data):
    with (root/name).open('x') as f:json.dump(data,f,indent=2)
def load_model(device):
    weight=root/'pointmaze_baseline_v2_epoch_6_object.ckpt'
    assert hashlib.sha256(weight.read_bytes()).hexdigest()==read('autodl-cpu-verification.json')['epoch6_object_sha256']
    model=torch.load(weight,map_location='cpu',weights_only=False)
    # Reconstruct the ViT with the installed library's initialized config fields.
    # Require every tensor to match and validate predictions against the source runtime.
    from transformers import ViTConfig, ViTModel
    original=model.encoder
    cfg=ViTConfig.from_dict(original.config.to_dict())
    encoder=ViTModel(cfg,add_pooling_layer=getattr(original,'pooler',None) is not None)
    encoder.load_state_dict(original.state_dict(),strict=True)
    model.encoder=encoder
    return model.to(device).eval()
transform=v2.Compose([v2.ToDtype(torch.float32,scale=True),v2.Normalize([.485,.456,.406],[.229,.224,.225]),v2.Resize(224)])
def image_tensor(images,device):
    return transform(torch.from_numpy(images).permute(0,3,1,2)).to(device)
@torch.inference_mode()
def generate(model,device,images,sid,folder):
    started=time.monotonic()
    stats=read('autodl-cpu-verification.json')
    mean=np.array(stats['action_mean']);scale=np.array(stats['action_std'])
    start,goal=image_tensor(images,device)
    g=model.encode({'pixels':goal[None,None]})['emb'][0,-1]
    selected=sampling_indices(sid);kept=[]
    def predict(tokens):
        pixels=start[None,None,None].expand(1,tokens.shape[1],1,-1,-1,-1)
        return model.rollout({'pixels':pixels},tokens.to(device),history_size=3)['predicted_emb'][0,:,-1]
    class Observer:
        def get_cost(self,info,a):
            kept.append(a[0,selected[len(kept)]].clone())
            return ((predict(a)-g)**2).sum(-1)[None].cpu()
    cost=ProjectedActionCost(Observer(),mean,scale,-np.ones(2),np.ones(2),5)
    solver=swm.solver.CEMSolver(model=cost,batch_size=1,num_samples=300,n_steps=30,topk=30,seed=42,device='cpu')
    solver.configure(action_space=Box(-1.,1.,(1,2)),n_envs=1,config=swm.PlanConfig(horizon=5,receding_horizon=5,action_block=5))
    final=solver.solve({'pixels':start.cpu()[None,None]})['actions'][0]
    raw=torch.cat([*kept,final[None]]).numpy().reshape(61,25,2)*scale+mean
    assert np.abs(raw).max()<1.00001 and len(kept)==30
    raw=np.concatenate([raw.clip(-1,1),np.zeros((1,25,2))]).astype(np.float32)
    tokens=torch.from_numpy(((raw-mean)/scale).reshape(1,62,5,10)).float()
    pred=predict(tokens).cpu().numpy()
    assert pred.shape==(62,192) and np.isfinite(pred).all()
    np.savez_compressed(folder/f'{sid:03d}.npz',actions=raw,P=pred,goal=g.cpu().numpy())
    return time.monotonic()-started
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['smoke','bank','replay_features']);args=ap.parse_args()
    torch.set_num_threads(4)
    if args.mode=='replay_features':
        model=load_model('cpu')
        with torch.inference_mode():
            for p in sorted((root/'replays').glob('*.npz')):
                with np.load(p) as f: images=f['frames']
                x=image_tensor(images,'cpu')
                e=torch.cat([model.encode({'pixels':chunk[:,None]})['emb'][:,-1] for chunk in x.split(16)]).numpy()
                np.save(p.with_suffix('.npy'),e)
        return
    smoke=args.mode=='smoke'
    device='cpu' if smoke else 'cuda'
    if not smoke:assert 'A100' in torch.cuda.get_device_name()
    t0=time.monotonic()
    model=load_model(device);imgs=np.load(root/'images.npz')['pixels']
    out=root/('smoke_actions' if smoke else 'actions');out.mkdir()
    times=[]
    for sid in range(1 if smoke else 200):
        times.append(generate(model,device,imgs[sid],sid,out))
        if not smoke and sid==0:
            estimate=time.monotonic()-t0+199*times[0]+16*60
            save('budget_check.json',dict(first_scene_s=times[0],projected_combined_seconds=estimate,cap=7200))
            if estimate>7200:
                print('STOP_BUDGET',flush=True);return
        if not smoke and time.monotonic()-t0>5400:raise RuntimeError('candidate budget exhausted')
    save(args.mode+'-receipt.json',dict(seconds=time.monotonic()-t0,per_scene_s=times,job=os.getenv('SLURM_JOB_ID'),torch=torch.__version__,device=device))
if __name__=='__main__':main()
