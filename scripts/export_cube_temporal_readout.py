"""Export frozen JEPA E/P features at five horizons on existing Cube dev193."""
import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from cube_state_readout import pool


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--worker',type=int,default=0);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--pilot',action='store_true')
    a=ap.parse_args();r=a.root;c=json.loads(a.protocol.read_text());ph=sha(a.protocol)
    a.output.mkdir(parents=True,exist_ok=True);attempt=a.output/('attempt-'+uuid.uuid4().hex);attempt.mkdir()
    sys.path.insert(0,str(r/'runs/cube-v2-scoring-release-001'))
    from jepawms_model_adapter import JepaAdapter
    import torch
    from tensordict import TensorDict
    os.environ['JEPAWM_DINOV2_REPO']=str(r/'runs/jepawms-dinov2-source-001')
    torch.hub.set_dir(str(r/'runs/jepawms-hf-assets-001/torch_hub'))
    model=JepaAdapter(r/'runs/jepawms-source-intake-001/source/49b87f6f4a8c620a509e51069676be24eb110338',r/'runs/jepawms-hf-assets-001/cube',r/'data/lewm/ogbench/cube_single_expert.h5',checkpoint='inference.pt',threads=4)
    (attempt/'identity.json').write_text(json.dumps({'protocol_sha256':ph,'model':model.provenance,'script_sha256':sha(__file__),'torch':torch.__version__,'numpy':np.__version__},indent=2))
    ids=(c['pilot_scene_ids'] if a.pilot else c['scene_ids'])[a.worker::a.workers]
    bank=r/'runs/cube-v2-development-002';assert sha(bank/'protocol.json')==c['physical_protocol_sha256']
    indices=np.array(c['steps'])-1
    with torch.inference_mode():
        for sid in ids:
            start=time.monotonic();name=f'scene-{sid:03d}';dest=a.output/name
            if dest.exists():
                done=json.loads((dest/'identity.json').read_text());assert done['protocol_sha256']==ph and done['paired_sha256']==sha(dest/'paired.npz');continue
            old=r/'runs/cube-state-readout-export-001'/name;identity=json.loads((old/'identity.json').read_text());assert sha(old/'paired.npz')==identity['paired_sha256']
            meta=json.loads((r/'runs/cube-score-intervention-jepa-001'/name/'result.json').read_text())
            source=r/'runs/diagnostic-hf-export-002/payload/cube_development_v2/scenes'/f'{sid:06d}/source_window.npz';assert sha(source)==meta['source_window_sha256']
            with np.load(source) as z:
                initial=z['pixels'][0].copy();proprio=np.concatenate([np.asarray(z[k][0]).reshape(-1) for k in model.cfg['data']['custom']['proprio_keys']])
            caps=[p for p in (r/'runs/cube-v2-development-inputs-002'/name).glob('capture-*') if (p/'result.json').exists() and json.loads((p/'result.json').read_text()).get('completed')];assert len(caps)==1
            afile=caps[0]/'candidate_actions.npy';assert sha(afile)==identity['action_sha256'];raw=np.load(afile)[0,:62];assert raw.shape==(62,25,5)
            physical=list(bank.glob('worker-*/'+name));assert len(physical)==1
            frames=[];xyz=[]
            for k in range(62):
                path=physical[0]/f'candidate-{k:03d}.npz';assert sha(path)==identity['physical_source_hashes'][k]
                with np.load(path) as z:frames.append(z['pixels'][indices].copy());xyz.append(z['cube_pos'][indices].copy())
            frames=np.stack(frames);xyz=np.stack(xyz)
            iv,ip=model.encode(initial[None],proprio[None])
            actions=model.wm.preprocessor.normalize_actions(torch.as_tensor(raw,dtype=torch.float32)).reshape(62,5,-1)
            E=[];P=[]
            for lo in range(0,62,4):
                n=min(4,62-lo)
                ctx=TensorDict({'visual':iv[:,None].expand(n,1,*iv.shape[1:]),'proprio':ip[:,None].expand(n,1,*ip.shape[1:])})
                p=model.wm.unroll(ctx,actions[lo:lo+n].transpose(0,1))['visual'][1:].transpose(0,1).cpu().numpy()
                e=model.encode(frames[lo:lo+n].reshape(-1,224,224,3)).cpu().numpy().reshape(n,5,1,16,16,384)
                assert p.shape==e.shape==(n,5,1,16,16,384)
                E.append(pool(e[:,:,0].reshape(-1,16,16,384),2).reshape(n,5,-1))
                P.append(pool(p[:,:,0].reshape(-1,16,16,384),2).reshape(n,5,-1))
            E=np.concatenate(E);P=np.concatenate(P)
            with np.load(old/'paired.npz') as previous:
                np.testing.assert_allclose(E[:,-1],previous['E_spatial2'],rtol=2e-5,atol=2e-5)
                np.testing.assert_allclose(P[:,-1],previous['P_spatial2'],rtol=2e-5,atol=2e-5)
                np.testing.assert_array_equal(xyz[:,-1],previous['xyz'])
                initial_xyz=previous['initial_xyz'].copy()
                diffs={'E':float(abs(E[:,-1]-previous['E_spatial2']).max()),'P':float(abs(P[:,-1]-previous['P_spatial2']).max())}
            temp=attempt/name;temp.mkdir();np.savez_compressed(temp/'paired.npz',E=E,P=P,xyz=xyz,initial_xyz=initial_xyz,steps=c['steps'])
            identity.update(protocol_sha256=ph,paired_sha256=sha(temp/'paired.npz'),endpoint_max_abs_difference=diffs,seconds=time.monotonic()-start,completed=True)
            (temp/'identity.json').write_text(json.dumps(identity,indent=2));temp.rename(dest)
            print('COMPLETE',sid,identity['seconds'],diffs,flush=True)


if __name__=='__main__':main()
