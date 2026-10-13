"""Validated read access to the shared Cube v2 replay bank."""
import hashlib
import json
from pathlib import Path
import numpy as np


def load_scene(root, sid, capture):
    root, capture = Path(root), Path(capture)
    hits=list(root.glob(f'worker-*/scene-{sid:03d}'))
    if (root/f'scene-{sid:03d}').exists():hits.append(root/f'scene-{sid:03d}')
    if len(hits)!=1:raise ValueError(f'Ambiguous/missing v2 scene {sid}: {hits}')
    folder=hits[0]
    meta=json.loads((folder/'result.json').read_text())
    expected_hash=hashlib.sha256((capture/'candidate_actions.npy').read_bytes()).hexdigest()
    assert meta['completed'] and meta['scene']==sid and meta['action_sha256']==expected_hash
    assert sorted(r['index'] for r in meta['candidates'])==list(range(62))
    bank=np.load(capture/'candidate_actions.npy',allow_pickle=False)[0,:62]
    frames,props,success=[],[],[]
    for k in range(62):
        path=folder/f'candidate-{k:03d}.npz'
        record=next(x for x in meta['candidates'] if x['index']==k)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(z['actions'],bank[k])
            frames.append(z['pixels'][[4,9,14,19,24]])
            props.append(z['proprio'][[4,9,14,19,24]])
            success.append(bool(z['success'][-1]))
            assert success[-1]==record['terminal_success']
    return np.stack(frames),np.stack(props),np.asarray(success,bool)
