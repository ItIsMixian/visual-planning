"""Collect existing Cube trajectories and seven case images, without simulation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); root=a.root; out=a.output
    out.mkdir(parents=True,exist_ok=False)
    source=root/'runs/cube193-attribution-001'
    summary=json.loads((source/'final_summary.json').read_text())
    cases=[s['scene'] for s in summary['groups']['without_expert']['scenes']
           if s['bank_has_endpoint_success'] and s['realized_selected_success']<1]
    assert len(cases)==7
    manifest=[]
    def read(file):
        raw=file.read_bytes()
        manifest.append({'path':str(file.relative_to(root)),'sha256':hashlib.sha256(raw).hexdigest()})
        return json.loads(raw)
    histories=[]; states=[]; metadata={}; case_arrays={}
    for folder in sorted((root/'runs/cube193-eval-001').glob('*-seed*/batch-*')):
        if not folder.is_dir(): continue
        scenes=read(folder/'scenes.json'); trace=np.asarray(read(folder/'success_trace.json'))
        assert trace.shape==(50,len(scenes))
        for i,s in enumerate(scenes):
            assert s['success']==bool(trace[:,i].any())
            histories.append(dict(arm_seed=folder.parent.name,**s,success_trace=trace[:,i].tolist()))
    assert len(histories)==193*6
    for folder in sorted(source.glob('batch-*')):
        if not folder.is_dir(): continue
        cfg=read(folder/'config.json'); states.extend(read(folder/'physical_states.json'))
        bank=read(root/'runs/cube193-bank-001'/folder.name/'config.json')
        for scene in cases:
            if scene not in cfg['scene_ids']: continue
            j=cfg['scene_ids'].index(scene); metadata[str(scene)]=bank['scenes'][j]
            for candidate in cfg['candidates']:
                file=folder/f'{candidate}_actual.npz'
                manifest.append({'path':str(file.relative_to(root)),'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
                with np.load(file,allow_pickle=False) as z:
                    case_arrays[f's{scene}_{candidate}_pixels']=z['pixels'][j]
                    case_arrays[f's{scene}_{candidate}_features']=z['features'][j]
    import hdf5plugin  # noqa: F401
    import h5py
    with h5py.File(root/'data/lewm/ogbench/cube_single_expert.h5') as f:
        for scene in cases:
            row=metadata[str(scene)]['row']
            for key,offset in [('initial',0),('goal',25)]:
                case_arrays[f's{scene}_{key}_pixels']=f['pixels'][row+offset]
                case_arrays[f's{scene}_{key}_cube_pos']=f['privileged_block_0_pos'][row+offset]
    np.savez_compressed(out/'case_images.npz',**case_arrays)
    for name,value in [('history50',histories),('physical_states',states),('case_metadata',metadata),('input_manifest',manifest)]:
        (out/f'{name}.json').write_text(json.dumps(value))
    shutil.copy2(__file__,out/'export_cube_case_evidence.py')
    with zipfile.ZipFile(out.with_suffix('.zip'),'x',compression=zipfile.ZIP_DEFLATED) as z:
        for file in sorted(out.iterdir()): z.write(file,file.name)
    print(json.dumps({'complete':True,'cases':cases,'history_records':len(histories),'zip':str(out.with_suffix('.zip'))}),flush=True)


if __name__=='__main__': main()
