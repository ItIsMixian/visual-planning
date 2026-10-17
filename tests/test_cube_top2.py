import sys
from pathlib import Path
import numpy as np
from scipy.optimize import check_grad
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from calibrate_cube_top2 import objective,prepare,predict


def test_gradient():
    rng=np.random.default_rng(4);x=rng.normal(size=(10,4));y=np.arange(10)%2;w=rng.normal(size=4)
    assert check_grad(lambda v:objective(v,x,y,.1)[0],lambda v:objective(v,x,y,.1)[1],w)<1e-6


def test_zero_retains_first_and_ties_fallback():
    labels=np.zeros(62,dtype=bool);labels[1]=True
    costs=np.arange(62,dtype=float);tied=costs.copy();tied[1]=0
    rows=prepare([dict(full=c,x=np.zeros((62,3)),labels=labels,eligible=True) for c in [costs,tied]])
    m=dict(weights=[0.,0.,0.,0.],rms=[1.,1.,1.]);np.testing.assert_array_equal(predict(rows,[0,1],m)[1],[0,.5]);m['weights'][-1]=1;np.testing.assert_array_equal(predict(rows,[0,1],m)[1],[1,.5])
