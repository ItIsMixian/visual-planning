"""Matched-context teacher forcing on saved features; not a new control policy."""
import argparse
import json
import os
from pathlib import Path
import shutil
import traceback


def main():
    p=argparse.ArgumentParser(__doc__)
    for n in ['root','candidates','reference','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    save=lambda n,v:(out/n).write_text(json.dumps(v,indent=2),encoding='utf-8')
    shutil.copy2(__file__,out/'executed_script.py')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    try:
        import numpy as np
        import torch
        from cube_model_adapter import load_cube_model
        torch.set_num_threads(4)
        model,cfg=load_cube_model(a.root.resolve(),save)
        source=a.candidates.resolve();config=json.loads((source/'config.json').read_text())
        bank=np.load(source/'candidate_actions.npy');sc=json.loads((a.reference/'scaler.json').read_text())
        z=np.load(source/'predicted_features.npz');init=torch.from_numpy(z['initial']);goal=torch.from_numpy(z['goal'])
        original=torch.from_numpy(z['predicted']);records=[]
        with torch.inference_mode():
            for k,name in enumerate(config['candidates']):
                actions=torch.from_numpy(((bank[:,k]-np.array(sc['mean']))/np.array(sc['scale'])).reshape(11,5,25)).float()
                ae=model.action_encoder(actions)
                actual=torch.from_numpy(np.load(source/f'{name}_actual.npz')['features'])
                truth=torch.cat([init[:,None],actual],dim=1)
                ar=[init]
                for h in range(5):
                    lo=max(0,h+1-cfg['predictor']['num_frames'])
                    reproduced=model.predict(torch.stack(ar[lo:],dim=1),ae[:,lo:h+1])[:,-1]
                    torch.testing.assert_close(reproduced,original[:,k,h],atol=1e-4,rtol=1e-5)
                    ar.append(reproduced)
                    tf=model.predict(truth[:,lo:h+1],ae[:,lo:h+1])[:,-1]
                    if h==0:torch.testing.assert_close(tf,reproduced)
                    for j,i in enumerate(config['scene_ids']):
                        records.append({'scene':i,'candidate':name,'step':(h+1)*5,
                            'autoregressive_error':float(((reproduced[j]-actual[j,h])**2).sum()),
                            'teacher_forced_error':float(((tf[j]-actual[j,h])**2).sum()),
                            'teacher_forced_goal_cost':float(((tf[j]-goal[j])**2).sum())})
        save('measurements.json',records)
        save('result.json',{'completed':True,'autoregressive_reproduction_pass':True,'first_block_match':True,
            'records':len(records),'context':'same last up to 3 feature frames and their paired action blocks',
            'limitation':'teacher forcing uses actual future observations; this is diagnostic, not a measured closed-loop policy'})
        print('TEACHER FORCE CHECK COMPLETE',flush=True)
    except BaseException:
        save('failure.json',{'traceback':traceback.format_exc()});raise


if __name__=='__main__':main()
