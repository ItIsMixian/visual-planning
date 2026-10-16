import sys
from pathlib import Path
import numpy as np
from scipy.optimize import check_grad
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from calibrate_cube_decision_head import loss_gradient,fit,predict,base_utility


def test_listwise_gradient_and_scene_offset_invariance():
    rng=np.random.default_rng(1);x=rng.normal(size=(3,5,4));b=rng.normal(size=(3,5));y=np.zeros((3,5));y[:,0]=1;w=rng.normal(size=4)
    assert check_grad(lambda z:loss_gradient(z,x,b,y,.1)[0],lambda z:loss_gradient(z,x,b,y,.1)[1],w)<1e-6
    np.testing.assert_allclose(loss_gradient(w,x,b,y,.1)[0],loss_gradient(w,x,b+7,y,.1)[0])


def test_zero_head_retains_native_order_and_test_labels_unused():
    rng=np.random.default_rng(2);rows=[dict(x=rng.normal(size=(62,4)),full=np.arange(62.),labels=np.arange(62)<3,eligible=True) for _ in range(3)]
    model=fit(rows,[0,1],'zero');u=predict(rows,[2],model)
    np.testing.assert_array_equal(u[0],base_utility(rows[2]));rows[2]['labels']=~rows[2]['labels'];np.testing.assert_array_equal(u,predict(rows,[2],model))
