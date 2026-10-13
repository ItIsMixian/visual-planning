import importlib.util
from pathlib import Path
import numpy as np
import json,hashlib,pytest

spec=importlib.util.spec_from_file_location('resume',Path(__file__).parents[1]/'scripts/resume_cube_v2.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def test_recovery_reuses_only_complete_matching_candidate(tmp_path):
    action=np.zeros((25,5),np.float32)
    data={k:np.zeros((25,3)) for k in ('qpos','qvel','ctrl','qacc','qacc_warmstart','integration_state','cube_pos')}
    data.update(actions=action,proprio=np.zeros((25,19)),pixels=np.zeros((25,224,224,3),np.uint8),
                goal_pos=np.zeros(3),distance_m=np.zeros(25),success=np.ones(25,bool))
    f=tmp_path/'candidate.npz';np.savez_compressed(f,**data)
    assert mod.valid_candidate(f,action)
    assert not mod.valid_candidate(f,action+1)
    data['success'][-1]=False;np.savez_compressed(f,**data)
    assert not mod.valid_candidate(f,action)
    f.write_bytes(b'incomplete zip');assert not mod.valid_candidate(f,action)
    assert not mod.valid_candidate(tmp_path/'missing.npz',action)


def test_recovery_finds_unfinished_partial_and_rejects_conflicting_copy(tmp_path):
    actions=np.zeros((62,25,5),np.float32)
    data={k:np.zeros((25,3)) for k in ('qpos','qvel','ctrl','qacc','qacc_warmstart','integration_state','cube_pos')}
    data.update(actions=actions[0],proprio=np.zeros((25,19)),pixels=np.zeros((25,224,224,3),np.uint8),
                goal_pos=np.zeros(3),distance_m=np.zeros(25),success=np.ones(25,bool))
    root=tmp_path/'bank';partial=root/'partials/scene-007';folder=partial/'scene-007';folder.mkdir(parents=True)
    (partial/'identity.json').write_text(json.dumps({'protocol_sha256':'frozen','source_hashes':{'replay':'hash'}}))
    np.savez_compressed(folder/'candidate-000.npz',**data)
    found=mod.available_candidates([root],7,actions,'frozen',{'replay':'hash'},'actions')
    assert list(found)==[0] and found[0].parent==folder
    final=root/'worker-03/scene-007';final.mkdir(parents=True)
    (final/'candidate-000.npz').write_bytes(found[0].read_bytes())
    def metadata():
        (final/'result.json').write_text(json.dumps({'completed':True,'scene':7,'action_sha256':'actions',
            'candidates':[{'index':0,'sha256':hashlib.sha256((final/'candidate-000.npz').read_bytes()).hexdigest()}]}))
    metadata();assert len(mod.available_candidates([root],7,actions,'frozen',{'replay':'hash'},'actions'))==1
    data['qpos'][0,0]=1.;np.savez_compressed(final/'candidate-000.npz',**data);metadata()
    with pytest.raises(AssertionError,match='Conflicting v2 copies'):
        mod.available_candidates([root],7,actions,'frozen',{'replay':'hash'},'actions')
