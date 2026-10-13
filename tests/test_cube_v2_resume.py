import importlib.util
from pathlib import Path
import numpy as np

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
