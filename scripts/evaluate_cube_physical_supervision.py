"""Evaluate fixed candidates with the unchanged native visual goal scorer."""
import argparse
import json
import time
import uuid
from pathlib import Path
import numpy as np
import torch
from tensordict import TensorDict
from cube_physical_training import build_model,PhysicalHead,FeatureCache,sha
from run_cube_physical_gpu_job import write_json


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','run','cache','training','output']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--deadline',type=float,required=True)
    a=ap.parse_args();a.output.mkdir(exist_ok=True,parents=True);split=json.loads((a.run/'split.json').read_text());sel=json.loads((a.training/'selection.json').read_text())
    if (a.output/'summary.json').exists():
        assert json.loads((a.output/'summary.json').read_text())['protocol_sha256']==sha(a.run/'protocol.json');return
    cache=FeatureCache(a.cache);wm,_=build_model(a.root,'cuda');head=PhysicalHead(a.run/'training-head/readout.npz').to('cuda')
    original={k:v.detach().cpu().clone() for k,v in wm.model.predictor.state_dict().items()};summaries={}
    for arm in ['frozen','control','physical']:
        dest=a.output/arm
        if (dest/'results.json').exists():
            summaries[arm]=json.loads((dest/'results.json').read_text());assert len(summaries[arm])==77;continue
        if dest.exists():dest.rename(a.output/('unfinished-'+arm+'-'+uuid.uuid4().hex))
        if arm=='frozen':wm.model.predictor.load_state_dict(original)
        else:wm.model.predictor.load_state_dict(torch.load(a.training/arm/sel['checkpoint'],map_location='cpu',weights_only=True))
        wm.eval().requires_grad_(False);dest.mkdir();rows=[]
        with torch.inference_mode():
            for sid in split['evaluation_scene_ids']:
                assert time.time()<a.deadline
                z=cache.scene(sid);actions=torch.as_tensor(np.array(z['actions']),device='cuda');goal=torch.as_tensor(np.array(z['goal']),device='cuda');predictions=[];coordinates=[];latent_errors=[]
                for lo in range(0,62,4):
                    n=min(4,62-lo);v=torch.as_tensor(np.array(z['initial_visual']),device='cuda')[None,None].expand(n,1,*z['initial_visual'].shape);p=torch.as_tensor(np.array(z['initial_proprio']),device='cuda')[None,None].expand(n,1,*z['initial_proprio'].shape)
                    pred=wm.unroll(TensorDict({'visual':v,'proprio':p}),actions[lo:lo+n].transpose(0,1))['visual'][1:].transpose(0,1)
                    real=torch.as_tensor(np.array(z['E'][lo:lo+n]),device='cuda')
                    latent_errors.append((pred-real).square().flatten(2).mean(2).cpu().numpy())
                    predictions.append((pred[:,-1]-goal).square().flatten(1).sum(1).cpu().numpy())
                    coordinates.append(head(pred.reshape(n*5,1,*pred.shape[2:])).reshape(n,5,3).cpu().numpy())
                scores=np.concatenate(predictions);coords=np.concatenate(coordinates);errors=np.concatenate(latent_errors);k=int(scores.argmin())
                folder=a.cache/f'scene-{sid:03d}';labels=np.load(folder/'success.npy');distance=np.load(folder/'distance_m.npy');meta=json.loads((folder/'identity.json').read_text())
                row={'scene':sid,'episode':meta['original_episode'],'selected':k,'success':bool(labels[k]),'distance_m':float(distance[k]),'coverage':bool(labels.any())}
                if arm=='frozen':
                    refs=list((a.root/'runs/cube-v2-development-jepa-002').glob(f'worker-*/scene-{sid:03d}/scores.npz'));assert len(refs)==1
                    with np.load(refs[0]) as ref:
                        old=ref['P'][:,-1];row.update(cpu_selected=int(old.argmin()),cpu_success=bool(labels[old.argmin()]),cpu_cost_max_abs_difference=float(abs(scores-old).max()),cpu_cost_close=bool(np.allclose(scores,old,rtol=1e-4,atol=1e-3)))
                np.savez_compressed(dest/f'scene-{sid:03d}.npz',scores=scores,predicted_xyz=coords,xyz=np.array(z['xyz']),latent_mse=errors,success=labels,distance_m=distance)
                rows.append(row);print('EVALUATED',arm,sid,flush=True)
        summaries[arm]=rows;write_json(dest/'results.json',rows)
    ix=np.random.default_rng(20261113).integers(0,77,(10000,77));report={'completed':True,'evaluation_episodes':77,'training_checkpoint':sel,'arms':{},'comparisons':{}}
    for arm,rows in summaries.items():
        assert len(rows)==77 and {x['episode'] for x in rows}==set(split['evaluation_episode_ids'])
        report['arms'][arm]={'successes':sum(x['success'] for x in rows),'mean_selected_distance_m':float(np.mean([x['distance_m'] for x in rows])),'rows':rows}
    for control in ['frozen','control']:
        p=np.array([x['success'] for x in summaries['physical']],int);b=np.array([x['success'] for x in summaries[control]],int);delta=p-b
        dist=np.array([x['distance_m'] for x in summaries['physical']])-np.array([x['distance_m'] for x in summaries[control]])
        report['comparisons']['physical_minus_'+control]={'rescued':int(((p==1)&(b==0)).sum()),'damaged':int(((p==0)&(b==1)).sum()),'success_difference':float(delta.mean()),'ci95':np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),'distance_difference_m':float(dist.mean()),'distance_ci95_m':np.quantile(dist[ix].mean(1),[.025,.975]).tolist()}
    report['protocol_sha256']=sha(a.run/'protocol.json');write_json(a.output/'summary.json',report);print('EVALUATION COMPLETE',flush=True)


if __name__=='__main__':main()
