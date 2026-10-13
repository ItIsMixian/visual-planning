import json,subprocess,sys
from pathlib import Path
import numpy as np


def test_legacy_local_index_maps_to_explicit_cohort_without_action_change(tmp_path):
    repo=Path(__file__).parents[1]
    source=tmp_path/'old/scene-003/capture-001';source.mkdir(parents=True)
    names=[f'cem_{t:02d}_{j}' for t in range(30) for j in range(2)]+['cem_final','zero','expert']
    cfg={'candidates':names,'scene_ids':[3],'scenes':[{'scene':0,'cohort_scene':3,'row':17738}]}
    (source/'config.json').write_text(json.dumps(cfg));(source/'result.json').write_text('{"completed":true}')
    actions=np.arange(63*25*5,dtype=np.float32).reshape(1,63,25,5)
    np.save(source/'candidate_actions.npy',actions)
    original=(source/'candidate_actions.npy').read_bytes()
    selection=tmp_path/'selection.json';selection.write_text('{"all_scene_ids":[3]}')
    output=tmp_path/'new'
    subprocess.run([sys.executable,str(repo/'scripts/prepare_cube_v2_inputs.py'),'--bank',str(tmp_path/'old'),
                    '--selection',str(selection),'--output',str(output)],check=True)
    c=json.loads((output/'selection.json').read_text())['scenes'][0]
    assert c['scene']==3 and c['capture_local_scene']==0 and c['row']==17738
    np.testing.assert_array_equal(np.load(output/'scene-003/capture-001/candidate_actions.npy'),actions[:,:62])
    assert (source/'candidate_actions.npy').read_bytes()==original
