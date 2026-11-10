"""Validate five-horizon exports and prepare isolated inputs for existing probes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def slice_horizon(z, steps, step):
    np.testing.assert_array_equal(z['steps'],steps)
    assert z['E'].shape==z['P'].shape==(62,5,1536)
    assert z['xyz'].shape==(62,5,3)
    h=steps.index(step)
    return dict(E_spatial2=z['E'][:,h],P_spatial2=z['P'][:,h],xyz=z['xyz'][:,h],initial_xyz=z['initial_xyz'])


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['data','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();cfg=json.loads(a.protocol.read_text());a.output.mkdir(exist_ok=False,parents=True)
    folders=sorted(a.data.glob('scene-*'));assert len(folders)==193
    assert {int(p.name.split('-')[1]) for p in folders}==set(cfg['scene_ids'])
    for step in cfg['steps']:(a.output/f'step-{step:02d}').mkdir()
    for folder in folders:
        m=json.loads((folder/'identity.json').read_text());assert m['protocol_sha256']==sha(a.protocol);assert m['paired_sha256']==sha(folder/'paired.npz')
        with np.load(folder/'paired.npz') as z:
            for h,step in enumerate(cfg['steps']):
                dest=a.output/f'step-{step:02d}'/folder.name;dest.mkdir()
                np.savez_compressed(dest/'paired.npz',**slice_horizon(z,cfg['steps'],step))
                identity=dict(m,source_temporal_sha256=m['paired_sha256'],paired_sha256=sha(dest/'paired.npz'),step=step)
                (dest/'identity.json').write_text(json.dumps(identity,indent=2))
    for step in cfg['steps']:
        for domain in ['E','P']:
            c=dict(cfg,feature_list=['spatial2'],fit_source=domain,target_mode='within_scene_centered',step=step)
            (a.output/f'protocol-{step:02d}-{domain}.json').write_text(json.dumps(c,indent=2))
    (a.output/'manifest.json').write_text(json.dumps({'completed':True,'scenes':193,'steps':cfg['steps'],'source_protocol_sha256':sha(a.protocol)}))


if __name__=='__main__':main()
