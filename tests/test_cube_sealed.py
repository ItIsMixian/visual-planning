import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_cube_sealed import select_eligible,prepare


def test_selection_uses_only_fixed_initial_eligibility_and_order():
    rows=[dict(scene=i,initial_goal_distance_m=d,outcome='ignored') for i,d in enumerate([.04,.1,.2,.3])]
    assert [r['scene'] for r in select_eligible(rows,2)]==[1,2]
    with pytest.raises(ValueError):select_eligible(rows,4)


def test_prepared_virtual_bank_survives_atomic_directory_publish(tmp_path,monkeypatch):
    import json
    import numpy as np
    h5py=pytest.importorskip('h5py')
    # Synthetic uncompressed fixture does not need the production compression plugin.
    import types
    monkeypatch.setitem(sys.modules,'hdf5plugin',types.ModuleType('hdf5plugin'))
    root=tmp_path/'root';out=root/'out';out.mkdir(parents=True);(root/'scaler.json').write_text('{"mean": [0], "scale": [1]}')
    cfg=dict(episodes=2,target_scenes=1,selection_seed=20261009,generation={'seed':7},scaler='scaler.json')
    for i in range(2):
        p=out/'collection'/f'episode-{i:04d}'/'attempt-test';p.mkdir(parents=True)
        (p/'result.json').write_text('{"completed": true}');(p/'provenance.json').write_text(json.dumps({'config':cfg['generation']}))
        with h5py.File(p/'trajectory.h5','w') as f:
            f['ep_len']=[201];f['ep_offset']=[0];f['ep_idx']=np.zeros(201,dtype=int);f['step_idx']=np.arange(201);f['privileged_block_0_pos']=np.column_stack([np.arange(201)*.01,np.zeros((201,2))]);f['action']=np.full((201,5),i)
    dest=prepare(root,out,cfg);sel=json.loads((dest/'selection.json').read_text());assert len(sel['all_scene_ids'])==1
    with h5py.File(dest/'fresh.h5') as f:assert f['action'][201,0]==1 and f['action'][0,0]==0
    assert prepare(root,out,cfg)==dest
