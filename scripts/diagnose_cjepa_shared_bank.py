"""C-JEPA P/T/E on immutable LeWM-generated PushT candidates and real replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from diagnose_lewm_planar import write


def clear_cache(model):
    for n in ['_init_cached_info','_goal_cached_info']:
        if hasattr(model,n):delattr(model,n)


def forecast(model,initial,actual,actions,teacher):
    """Single-frame predictor contract; fail rather than change chunk semantics."""
    import torch
    from src.custom_codes.hungarian import reorder_slots_to_match_AP
    assert model.predictor.pred_frames==1,'Multi-frame prediction requires an explicitly audited intervention'
    act=model.action_encoder(actions).unsqueeze(-2)
    generated=[initial]
    for t in range(actions.shape[1]):
        context=torch.cat([initial[:,None],actual[:,:t]],dim=1) if teacher else torch.stack(generated,dim=1)
        context=torch.cat([context,act[:,:t+1]],dim=-2)[:,-model.history_size:]
        pred=model.predict(context,use_inference_function=True)
        pred=reorder_slots_to_match_AP(pred,context[:,-1,:-2],cost_type='mse',slot_dim=context.shape[-2]-2)
        generated.append(pred[:,0,:-1])
    return torch.stack(generated[1:],dim=1)


def native_cost(model,state,goal):
    """Use the actual published criterion, including the proprio component."""
    import torch
    n=state.shape[0]
    d={'proprio':torch.empty(1,n,1,4),
       'predicted_pixels_embed':state[None,:,:,:-1],
       'pixels_goal_embed':goal[None,None,None,:-1].expand(1,n,1,-1,-1),
       'predicted_proprio_embed':state[None,:,:,-1],
       'proprio_goal_embed':goal[None,None,None,-1].expand(1,n,1,-1)}
    return model.criterion(d,torch.empty(1,n,5,10))[0]


def main():
    ap=argparse.ArgumentParser(__doc__)
    for n in ['root','protocol','cjepa_protocol','bank','output']:ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1);ap.add_argument('--limit',type=int)
    ap.add_argument('--scene-ids',help='Only these missing scene IDs, in a fresh recovery output directory')
    ap.add_argument('--reference-dir',type=Path,help='Check all three native-cost curves against the archived run before accepting a scene')
    ap.add_argument('--published-checkpoint',type=Path)
    ap.add_argument('--repo',type=Path)
    ap.add_argument('--weights',type=Path,help='Strict model.state_dict override on the published architecture')
    ap.add_argument('--weights-sha256')
    ap.add_argument('--data-h5',type=Path,help='Byte-equivalent selected frames and full proprio column')
    ap.add_argument('--encoder-device',choices=['cpu','cuda'],default='cpu')
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if a.encoder_device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    import torch,h5py
    if a.data_h5 is None:import hdf5plugin
    from torchvision.transforms import v2
    from sklearn.preprocessing import StandardScaler
    from cjepa_model_adapter import load_cjepa,planning_info
    torch.set_num_threads(4);torch.manual_seed(42)
    cfg=json.loads(a.protocol.read_text());assert cfg['task']=='pusht'
    model=load_cjepa(a.root,lambda n,v:write(a.output/n,v),published_checkpoint=a.published_checkpoint,repo=a.repo,weights=a.weights,weights_sha256=a.weights_sha256)
    projection=model.proprio_encoder.patch_embed
    np.savez(a.output/'proprio_metric.npz',W=projection.weight.detach().cpu().numpy()[:,:,0],bias=projection.bias.detach().cpu().numpy())
    if a.encoder_device=='cuda':
        assert 'A100' in torch.cuda.get_device_name()
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        # Keep slot initialization, matching, and forecasting on the original CPU path.
        # Only the deterministic visual feature extractor is placed on the A100.
        class FrameEncoder(torch.nn.Module):
            def __init__(self,encoder):
                super().__init__();self.encoder=encoder.cuda()
            def forward(self,frames):
                features=self.encoder(frames.cuda())['features']
                return {'features':features.cpu()}
        model.encoder=FrameEncoder(model.encoder)
        # Official get_cost follows the device of the first model parameter.
        # Expose its original CPU device without changing the model's operations.
        model.register_parameter('_eval_device_anchor',torch.nn.Parameter(torch.empty(0),requires_grad=False))
    assert model.predictor.pred_frames==1
    transform=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize([.485,.456,.406],[.229,.224,.225]),v2.Resize(196),v2.CenterCrop(196)])
    mean,scale=np.array(cfg['action_mean']),np.array(cfg['action_scale'])
    sources={}
    for p in a.bank.rglob('scene-*/result.json'):
        r=json.loads(p.read_text())
        if r.get('completed'):
            assert r['scene'] not in sources
            sources[r['scene']]=p.parent
    scenes=cfg['scenes'][a.shard::a.shards]
    if a.scene_ids:
        ids=set(map(int,a.scene_ids.split(',')));assert ids <= {s['scene'] for s in cfg['scenes']}
        scenes=[s for s in cfg['scenes'] if s['scene'] in ids]
    if a.limit:scenes=scenes[:a.limit]
    assert all(s['scene'] in sources for s in scenes)
    with h5py.File(a.data_h5 or cfg['dataset']) as f,torch.inference_mode():
        normalization_dataset=str(a.data_h5 or cfg.get('normalization_dataset',cfg['dataset']))
        with h5py.File(normalization_dataset) as training_source:
            prop=StandardScaler().fit(training_source['proprio'][:])
        write(a.output/'normalization.json',dict(action_mean=mean.tolist(),action_scale=scale.tolist(),proprio_mean=prop.mean_.tolist(),proprio_scale=prop.scale_.tolist(),source_dataset=normalization_dataset))
        write(a.output/'protocol_identity.json',dict(shared_protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),cjepa_protocol_sha256=hashlib.sha256(a.cjepa_protocol.read_bytes()).hexdigest()))
        if a.data_h5:
            required={s['row']+off for s in scenes for off in [0,25]}
            assert required <= set(f['available_pixel_rows'][:].tolist())
        for scene in scenes:
            started=time.monotonic();sid=scene['scene'];row=scene['row'];bank=sources[sid];out=a.output/f'scene-{sid:03d}';out.mkdir()
            raw=np.load(bank/'actions.npy',allow_pickle=False);assert raw.shape==(62,25,2)
            actions=torch.from_numpy(((raw-mean)/scale).reshape(62,5,10)).float()
            pair=transform(torch.from_numpy(np.stack([f['pixels'][row],f['pixels'][row+25]])).permute(0,3,1,2))
            pp=torch.from_numpy(prop.transform(np.stack([f['proprio'][row],f['proprio'][row+25]]))).float()
            def info(n):
                return planning_info(pair,pp,actions[:n],sid,row)
            clear_cache(model);torch.manual_seed(42)
            data=info(62);p_cost=model.get_cost(data,actions[None]).clone()
            native=data['predicted_embedding'][0,:,1:,:-1].clone()
            initial=data['embed'][0,:,0,:-1].clone()
            initial_slots=data['prev_slot'].clone()
            goal=torch.cat([data['pixels_goal_embed'][0,0,0],data['proprio_goal_embed'][0,0,0][None]],dim=-2).clone()
            # Re-run the first candidate alone with the same slot initialization.
            clear_cache(model);torch.manual_seed(42)
            single=model.get_cost(info(1),actions[:1][None])
            torch.testing.assert_close(single[0,0],p_cost[0,0],rtol=2e-4,atol=2e-4)
            with np.load(bank/'features.npz',allow_pickle=False) as z:
                states=z['states'].copy();goal_state=z['goal_state'].copy()
            with np.load(bank/'replay_pixels.npz',allow_pickle=False) as z:frames=z['pixels']
            actual=[]
            for lo in range(0,62,4):
                hi=min(lo+4,62);n=hi-lo
                images=transform(torch.from_numpy(frames[lo:hi]).permute(0,1,4,2,3).reshape(n*5,3,224,224)).reshape(n,5,3,196,196)
                st=states[lo:hi,4::5];raw_prop=np.concatenate([st[:,:,:2],st[:,:,5:7]],axis=-1)
                proprio=torch.from_numpy(prop.transform(raw_prop.reshape(-1,4)).reshape(n,5,4)).float()
                encoded=model.encode({'pixels':images,'proprio':proprio,'prev_slot':initial_slots.expand(n,-1,-1).clone()},proprio_key='proprio')
                actual.append(encoded['embed'])
            actual=torch.cat(actual)
            free=forecast(model,initial,actual,actions,False)
            forced=forecast(model,initial,actual,actions,True)
            torch.testing.assert_close(free,native,rtol=2e-4,atol=2e-4)
            torch.testing.assert_close(free[:,0],forced[:,0],rtol=0,atol=0)
            scores={k:torch.stack([native_cost(model,z[:,t:t+1],goal) for t in range(5)],dim=1).numpy() for k,z in [('P',free),('T',forced),('E',actual)]}
            np.testing.assert_allclose(scores['P'][:,-1],p_cost[0].numpy(),rtol=2e-4,atol=2e-4)
            if a.reference_dir:
                diff={}
                with np.load(a.reference_dir/f'scene-{sid:03d}.npz') as saved:
                    for k in 'PTE':
                        ref=saved[k];assert ref.shape==scores[k].shape==(62,5)
                        diff[k]=float(np.max(np.abs(ref-scores[k])))
                        np.testing.assert_allclose(scores[k],ref,atol=2e-4,rtol=2e-4)
                write(out/'native-cost-check.json',diff)
            source=json.loads((bank/'result.json').read_text());success=np.array([m[-1]['success'] for m in source['physical']]);selected={k:int(v[:,-1].argmin()) for k,v in scores.items()}
            np.save(out/'actions.npy',raw);write(out/'bank.json',dict(sha256=hashlib.sha256((out/'actions.npy').read_bytes()).hexdigest(),source=str(bank),source_actions_sha256=hashlib.sha256((bank/'actions.npy').read_bytes()).hexdigest()))
            np.savez_compressed(out/'features.npz',initial=initial[0].numpy(),goal=goal.numpy(),goal_state=goal_state,P=free.numpy(),T=forced.numpy(),E=actual.numpy(),states=states,**{k+'_cost':v for k,v in scores.items()})
            write(out/'result.json',dict(completed=True,model='cjepa',scene=sid,row=row,selected=selected,selected_success={k:bool(success[i]) for k,i in selected.items()},coverage=bool(success.any()),physical=source['physical'],seconds=time.monotonic()-started,batch_single_equal=True,native_rollout_equal=True,first_step_equal=True))
            print('CJ SCENE',sid,{k:bool(success[i]) for k,i in selected.items()},round(time.monotonic()-started,1),flush=True)
    write(a.output/'result.json',dict(completed=True,scenes=len(scenes)))


if __name__=='__main__':main()
