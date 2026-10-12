"""Cached-image controls: native projector versus raw CLS, and goal+24 versus+25."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True)
    save=lambda n,x:(args.output/n).write_text(json.dumps(x,indent=2),encoding='utf-8')
    import hdf5plugin
    import h5py
    import numpy as np
    import torch
    from torchvision.transforms import v2
    from scipy.stats import spearmanr
    from cube_model_adapter import load_cube_model
    torch.set_num_threads(4);torch.manual_seed(42)
    model,cfg=load_cube_model(args.root,save)
    transform=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225]),v2.Resize(224)])
    def encode(images):
        cls=[];native=[]
        with torch.inference_mode():
            for i in range(0,len(images),16):
                x=transform(torch.from_numpy(np.stack(images[i:i+16])).permute(0,3,1,2))
                c=model.encoder(x,interpolate_pos_encoding=True).last_hidden_state[:,0]
                cls.append(c.numpy());native.append(model.projector(c).numpy())
        return np.concatenate(cls),np.concatenate(native)
    protocol=json.loads(args.protocol.read_text());results=[];provenance=[]
    source=args.root/'runs/cube193-final-round-001'
    with h5py.File(args.root/'data/lewm/ogbench/cube_single_expert.h5') as data:
        for item in protocol['scenes']:
            scene=item['scene'];folder=source/f'scene-{scene:03d}'
            cap=next(folder.glob('capture-*/config.json'));bank=json.loads(cap.read_text());row=bank['scenes'][0]['row']
            replay=next(p for p in folder.glob('replay-*') if (p/'result.json').exists())
            names=[f'final_{i:03d}' for i in item['indices']]
            goals=[data['pixels'][row+g] for g in [24,25]]
            images=[];hashes={}
            for n in names:
                with np.load(replay/f'{n}_actual.npz',allow_pickle=False) as f:im=f['pixels'][0,-1]
                images.append(im);hashes[n]=hashlib.sha256(im.tobytes()).hexdigest()
            cl,native=encode(goals+images)
            old={r['candidate']:r for r in json.loads((replay/'measurements.json').read_text()) if r['step']==25}
            xyz={r['candidate']:r['cube_pos'] for group in json.loads((replay/'physical_states.json').read_text()) for r in group if r['step']==25}
            scored=[]
            for j,n in enumerate(names):
                r={'candidate':n}
                for gi,g in enumerate([24,25]):
                    r[f'distance_goal{g}']=float(np.linalg.norm(np.array(xyz[n])-data['privileged_block_0_pos'][row+g]))
                    r[f'native_goal{g}']=float(np.sum((native[j+2]-native[gi])**2))
                    r[f'cls_goal{g}']=float(np.sum((cl[j+2]-cl[gi])**2))
                np.testing.assert_allclose(r['native_goal25'],old[n]['actual_goal_cost'],rtol=2e-4,atol=.003)
                np.testing.assert_allclose(r['distance_goal25'],old[n]['actual_distance_m'],rtol=0,atol=1e-7)
                scored.append(r)
            metrics={}
            for g in [24,25]:
                d=np.array([r[f'distance_goal{g}'] for r in scored])
                for layer in ['native','cls']:
                    c=np.array([r[f'{layer}_goal{g}'] for r in scored]);rho=None if np.ptp(c)==0 or np.ptp(d)==0 else float(spearmanr(c,d).statistic)
                    metrics[f'{layer}_goal{g}_rho_zero_filled']=rho or 0
                    metrics[f'{layer}_goal{g}_rho']=rho
            results.append({'scene':scene,'metrics':metrics,'candidates':scored})
            provenance.append({'scene':scene,'pixels_sha256':hashes,'goal24_sha256':hashlib.sha256(goals[0].tobytes()).hexdigest(),'goal25_sha256':hashlib.sha256(goals[1].tobytes()).hexdigest()})
            save('progress.json',{'completed':len(results),'total':len(protocol['scenes'])})
            print('LAYER_VERIFIED',scene,flush=True)
    save('metrics.json',{'complete':True,'scenes':results,'inputs':provenance,'protocol_sha256':hashlib.sha256(args.protocol.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Same frozen candidates optimized for goal25. Only scorer feature layer or goal frame changes; no replanning or checkpoint change. Native goal25 exactly rechecked against archived evaluation.'})


if __name__=='__main__':main()
