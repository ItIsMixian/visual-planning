"""Cache frozen native visual/proprio features for matched predictor fine-tuning."""
import argparse
import json
import time
import uuid
from pathlib import Path
import numpy as np
import torch
from tensordict import TensorDict
from cube_physical_training import build_model,sha


def encode(wm,pixels,proprio=None):
    visual=torch.as_tensor(pixels).permute(0,3,1,2)[:,None]
    if proprio is None:return wm.encode(visual)[:,0].cpu().numpy()
    z=wm.encode(TensorDict({'visual':visual,'proprio':torch.as_tensor(proprio,dtype=torch.float32)[:,None]}))
    return z['visual'][:,0].cpu().numpy(),z['proprio'][:,0].cpu().numpy()


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','run','output']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--device',choices=['cpu','cuda'],required=True);ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--worker',type=int,default=0);ap.add_argument('--workers',type=int,default=1)
    a=ap.parse_args();split=json.loads((a.run/'split.json').read_text());ph=sha(a.run/'protocol.json');a.output.mkdir(exist_ok=True,parents=True)
    wm,cfg=build_model(a.root,a.device);ids=(split['train_scene_ids'][:2] if a.pilot else sorted(split['train_scene_ids']+split['evaluation_scene_ids']))[a.worker::a.workers]
    metadata={'protocol_sha256':ph,'device':a.device,'scenes':ids,'torch':torch.__version__,'checkpoint_sha256':sha(a.root/'runs/jepawms-hf-assets-001/cube/inference.pt'),'complete':False}
    identity_file=a.output/('identity.json' if a.workers==1 else f'identity-worker-{a.worker}.json')
    identity_file.write_text(json.dumps(metadata,indent=2))
    with torch.inference_mode():
        for sid in ids:
            started=time.monotonic();name=f'scene-{sid:03d}'
            if (a.output/name).exists():
                done=json.loads((a.output/name/'identity.json').read_text());assert done['protocol_sha256']==ph and done['device']==a.device
                assert all(sha(a.output/name/n)==h for n,h in done['file_hashes'].items());continue
            temp=a.output/('attempt-'+name+'-'+uuid.uuid4().hex);temp.mkdir()
            old=json.loads((a.root/'runs/cube-state-readout-export-001'/name/'identity.json').read_text())
            meta=json.loads((a.root/'runs/cube-score-intervention-jepa-001'/name/'result.json').read_text())
            source=a.root/'runs/diagnostic-hf-export-002/payload/cube_development_v2/scenes'/f'{sid:06d}/source_window.npz';assert sha(source)==meta['source_window_sha256']
            with np.load(source) as z:
                initial=z['pixels'][0].copy();goal=z['pixels'][25].copy();initial_prop=np.concatenate([np.asarray(z[k][0]).reshape(-1) for k in cfg['data']['custom']['proprio_keys']])
            caps=[p for p in (a.root/'runs/cube-v2-development-inputs-002'/name).glob('capture-*') if (p/'result.json').exists() and json.loads((p/'result.json').read_text()).get('completed')];assert len(caps)==1
            actionfile=caps[0]/'candidate_actions.npy';assert sha(actionfile)==old['action_sha256'];raw=np.load(actionfile)[0,:62]
            actions=wm.preprocessor.normalize_actions(torch.as_tensor(raw,dtype=torch.float32)).reshape(62,5,-1).cpu().numpy()
            loc=list((a.root/'runs/cube-v2-development-002').glob('worker-*/'+name));assert len(loc)==1
            frames=[];props=[];xyz=[]
            for candidate in range(62):
                file=loc[0]/f'candidate-{candidate:03d}.npz';assert sha(file)==old['physical_source_hashes'][candidate]
                with np.load(file) as z:
                    frames.append(z['pixels'][[4,9,14,19,24]].copy());props.append(z['proprio'][[4,9,14,19,24]].copy());xyz.append(z['cube_pos'][[4,9,14,19,24]].copy())
            frames=np.stack(frames);props=np.stack(props);xyz=np.stack(xyz)
            iv,ip=encode(wm,initial[None],initial_prop[None]);goal_z=encode(wm,goal[None])[0]
            ef=np.lib.format.open_memmap(temp/'E.npy',mode='w+',dtype='float32',shape=(62,5,1,16,16,384))
            qp=np.lib.format.open_memmap(temp/'proprio.npy',mode='w+',dtype='float32',shape=(62,5,*ip.shape[1:]))
            images=frames.reshape(-1,224,224,3);pr=props.reshape(-1,props.shape[-1])
            for lo in range(0,len(images),4):
                v,p=encode(wm,images[lo:lo+4],pr[lo:lo+4]);ef.reshape(-1,1,16,16,384)[lo:lo+4]=v;qp.reshape(-1,*ip.shape[1:])[lo:lo+4]=p
            ef.flush();qp.flush()
            pooled=ef[:,-1,0].astype(np.float64).reshape(62,2,8,2,8,384).mean((2,4)).reshape(62,1536)
            with np.load(a.root/'runs/cube-state-readout-export-001'/name/'paired.npz') as old_features:
                tol=1e-4 if a.device=='cuda' else 2e-5
                np.testing.assert_allclose(pooled,old_features['E_spatial2'],rtol=tol,atol=tol)
                endpoint_error=float(abs(pooled-old_features['E_spatial2']).max())
            del ef,qp
            for key,value in [('initial_visual',iv[0]),('initial_proprio',ip[0]),('goal',goal_z),('actions',actions),('xyz',xyz)]:np.save(temp/(key+'.npy'),value)
            with np.load(a.root/'runs/cube-score-intervention-jepa-001'/name/'scores.npz') as z:
                np.save(temp/'success.npy',z['success']);np.save(temp/'distance_m.npy',z['distance_m'])
            old.update(protocol_sha256=ph,device=a.device,endpoint_encoder_max_difference=endpoint_error,file_hashes={p.name:sha(p) for p in temp.glob('*.npy')},seconds=time.monotonic()-started)
            (temp/'identity.json').write_text(json.dumps(old,indent=2));temp.rename(a.output/name);print('CACHED',sid,old['seconds'],flush=True)
    metadata['complete']=True;identity_file.write_text(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
