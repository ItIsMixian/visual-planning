"""Read-only export of existing development latents and Cube v2 coordinates."""
import argparse,hashlib,json,concurrent.futures,zipfile
from pathlib import Path
import numpy as np
from cube_state_readout import pool


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def work(task):
    root,out,sid=task;E=root/'runs/cube-score-intervention-jepa-001'/f'scene-{sid:03d}';P=root/'runs/cube-predicted-region-001'/E.name
    em=json.loads((E/'result.json').read_text());pm=json.loads((P/'result.json').read_text());assert em['completed'] and pm['completed'];assert all(em[k]==pm[k] for k in ['scene','row','action_sha256'])
    bank=root/'runs/cube-v2-development-002';folders=list(bank.glob(f'worker-*/{E.name}'));assert len(folders)==1;physical=folders[0];bm=json.loads((physical/'result.json').read_text());assert bm['completed'] and bm['action_sha256']==em['action_sha256'] and bm['row']==em['row']
    refs=list((root/'runs/cube-v2-development-jepa-002').glob(f'worker-*/{E.name}/result.json'));assert len(refs)==1;ref=json.loads(refs[0].read_text());assert all(ref[k]==em[k] for k in ['scene','row','action_sha256'])
    arrays={};hashes={}
    for key,folder,filename in [('E',E,'original_features.npz'),('P',P,'predicted_features.npz')]:
        path=folder/filename;hashes[key]=sha(path)
        with np.load(path,allow_pickle=False) as z:
            f=z['features'];assert f.shape==(63,1,16,16,384) and np.isfinite(f).all();arrays[key+'_spatial2']=pool(f[1:,0],2);arrays[key+'_global']=pool(f[1:,0],1)
    xyz=[];initial=[];physical_hashes=[];records={x['index']:x for x in bm['candidates']}
    for k in range(62):
        path=physical/f'candidate-{k:03d}.npz';h=sha(path);assert h==records[k]['sha256'];physical_hashes.append(h)
        with np.load(path,allow_pickle=False) as z:xyz.append(z['cube_pos'][-1].copy());initial.append(z['initial_cube_pos'].copy());assert z['cube_pos'].shape==(25,3)
    arrays.update(xyz=np.stack(xyz),initial_xyz=np.stack(initial));dest=out/E.name;dest.mkdir();np.savez_compressed(dest/'paired.npz',**arrays)
    identity={k:em[k] for k in ['scene','row','action_sha256']};identity.update(original_episode=ref['original_episode'],feature_sources=hashes,physical_source_hashes=physical_hashes,physical_protocol_sha256=sha(bank/'protocol.json'),paired_sha256=sha(dest/'paired.npz'));(dest/'identity.json').write_text(json.dumps(identity,indent=2));return sid


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','output','archive']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(exist_ok=False,parents=True);ids=sorted(int(p.name.split('-')[1]) for p in (a.root/'runs/cube-predicted-region-001').glob('scene-*'));assert len(ids)==193
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        for i,_ in enumerate(executor.map(work,[(a.root,a.output,s) for s in ids]),1):
            if i%20==0:print('EXPORTED',i,193,flush=True)
    manifest={'completed':True,'scenes':193,'sealed_set_accessed':False,'inference_or_replay':False,'source_hashes':{p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('cube_state_readout.py')]}};(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile(a.archive,'x',zipfile.ZIP_DEFLATED) as z:
        for p in a.output.rglob('*'):
            if p.is_file():z.write(p,str(p.relative_to(a.output)))
    print('ARCHIVE',a.archive.stat().st_size,sha(a.archive),flush=True)


if __name__=='__main__':main()
