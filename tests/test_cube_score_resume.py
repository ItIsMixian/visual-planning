import importlib.util,json
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('scores',Path(__file__).parents[1]/'scripts/resume_cube_scores.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def test_completed_score_reuse_requires_matching_identity_labels_and_witness(tmp_path):
    values=np.repeat(np.arange(1.,63.)[:,None],5,1);truth=np.zeros(62,bool);truth[0]=True
    np.savez(tmp_path/'scores.npz',P=values,T=values,E=values,success=truth,P_mse=np.zeros((62,5)),T_mse=np.zeros((62,5)))
    np.savez(tmp_path/'selected_features.npz',goal=np.zeros(1),P=np.ones(1),T=np.ones(1),E=np.ones(1))
    r=dict(completed=True,scene=7,row=123,action_sha256='actions',selected={k:0 for k in 'PTE'},selected_success={k:True for k in 'PTE'},first_step_P_T_equal=True)
    (tmp_path/'result.json').write_text(json.dumps(r))
    assert mod.validate(tmp_path,7,123,'actions',truth)['completed']
    with pytest.raises(AssertionError):mod.validate(tmp_path,7,124,'actions',truth)
    with pytest.raises(AssertionError):mod.validate(tmp_path,7,123,'different',truth)
    np.savez(tmp_path/'selected_features.npz',goal=np.zeros(1),P=np.array([2.]),T=np.ones(1),E=np.ones(1))
    with pytest.raises(AssertionError):mod.validate(tmp_path,7,123,'actions',truth)
