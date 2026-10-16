import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from calibrate_cube_cost_ranker import fit_ranker,PRIOR,pairs


def test_uninformative_pairs_retain_baseline_prior():
    w,info=fit_ranker(np.zeros((4,3)),np.ones(4)/4,.1,False)
    np.testing.assert_allclose(w,PRIOR);assert info['converged']


def test_success_failure_orientation_and_bounds():
    d=np.tile([-1.,1.,0.],(4,1));w,_=fit_ranker(d,np.ones(4)/4,.01,True)
    assert np.all(w>=0) and d[0]@w>0


def test_training_scenes_get_equal_total_weight():
    scenes=[{'x':np.array([[0,0,0],[1,1,1]]),'y':np.array([True,False]),'eligible':True},{'x':np.arange(12).reshape(4,3),'y':np.array([True,False,False,False]),'eligible':True}]
    d,w=pairs(scenes,[0,1]);assert len(d)==4 and np.isclose(w[0],.5) and np.isclose(w[1:].sum(),.5)
