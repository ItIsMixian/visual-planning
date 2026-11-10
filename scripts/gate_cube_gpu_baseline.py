"""Training-episode-only CUDA baseline acceptance before any fine-tuning."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from tensordict import TensorDict
from cube_physical_training import build_model,FeatureCache


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','run','cache','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists();assert torch.cuda.device_count()==1
    split=json.loads((a.run/'split.json').read_text());wm,_=build_model(a.root,'cuda');cache=FeatureCache(a.cache);results=[]
    with torch.inference_mode():
        for sid in split['train_scene_ids'][:2]:
            z=cache.scene(sid);scores=[];actions=torch.as_tensor(np.array(z['actions']),device='cuda');goal=torch.as_tensor(np.array(z['goal']),device='cuda')
            for lo in range(0,62,4):
                n=min(4,62-lo);v=torch.as_tensor(np.array(z['initial_visual']),device='cuda')[None,None].expand(n,1,*z['initial_visual'].shape);p=torch.as_tensor(np.array(z['initial_proprio']),device='cuda')[None,None].expand(n,1,*z['initial_proprio'].shape)
                pred=wm.unroll(TensorDict({'visual':v,'proprio':p}),actions[lo:lo+n].transpose(0,1))['visual'][-1]
                scores.append((pred-goal).square().flatten(1).sum(1).cpu().numpy())
            scores=np.concatenate(scores);refs=list((a.root/'runs/cube-v2-development-jepa-002').glob(f'worker-*/scene-{sid:03d}/scores.npz'));assert len(refs)==1
            with np.load(refs[0]) as z:old=z['P'][:,-1].copy()
            np.testing.assert_allclose(scores,old,rtol=1e-4,atol=1e-3);assert scores.argmin()==old.argmin()
            results.append({'scene':sid,'max_cost_difference':float(abs(scores-old).max()),'winner_equal':True})
    a.output.write_text(json.dumps({'passed':True,'training_scenes_only':True,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'results':results},indent=2));print('GPU BASELINE GATE PASSED',flush=True)


if __name__=='__main__':main()
