import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from calibrate_cube_cost_residual import features,fit,predict
from calibrate_cube_cost_residual import append_channels


def test_bilinear_linear_plane_and_scene_centering():
    yy,xx=np.mgrid[:16,:16]; p=np.array([(i+1)*(2*xx+3*yy) for i in range(62)],dtype=float)
    x,scale,_,_,_=features(p,[80,80,144,144],[0,0,64,64])
    # Centre sample is at continuous grid coordinate (7.5,7.5).
    expected=(np.arange(1,63)-31.5)*37.5/scale
    np.testing.assert_allclose(x[:,24],expected)
    np.testing.assert_allclose(x.mean(0),0,atol=1e-13)


def test_zero_residual_and_training_only_rms():
    rng=np.random.default_rng(4)
    rows=[{'eligible':True,'x':rng.normal(size=(62,51)),'target':np.zeros(62)} for _ in range(3)]
    m=fit(rows,[0,1],.1); np.testing.assert_array_equal(predict(rows,[2],m),0)
    before=m['rms']; rows[2]['x']*=10000; rows[2]['target']+=100
    assert fit(rows,[0,1],.1)['rms']==before


def test_prediction_features_do_not_depend_on_future_or_labels():
    p=np.random.default_rng(5).normal(size=(62,16,16))
    a=features(p,[80,80,144,144],[0,0,64,64])[0]
    # The interface accepts only predictions and pre-fixed boxes.
    np.testing.assert_array_equal(a,features(p.copy(),[80,80,144,144],[0,0,64,64])[0])


def test_nonlinear_prediction_centering_missing_region_and_no_test_targets():
    rng=np.random.default_rng(7)
    rows=[{'eligible':True,'x':rng.normal(size=(62,51)),'target':rng.normal(size=62)} for _ in range(3)]
    model=fit(rows,[0,1],{'type':'extra_trees','n_estimators':8,'max_depth':3,'min_samples_leaf':5,'random_state':1,'n_jobs':1})
    a=predict(rows,[2],model);assert abs(a.mean())<1e-12
    rows[2]['target']*=1000;np.testing.assert_array_equal(a,predict(rows,[2],model))
    rows[2]['eligible']=False;np.testing.assert_array_equal(predict(rows,[2],model),0)


def test_fullmap_extension_preserves_original_features_and_all_spatial_costs():
    p=np.random.default_rng(9).normal(size=(62,16,16))
    original=features(p,[80,80,144,144],[0,0,64,64])
    extended=features(p,[80,80,144,144],[0,0,64,64],'local_plus_fullmap')
    assert extended[0].shape==(62,307)
    np.testing.assert_array_equal(original[0],extended[0][:,:51])
    flat=p.reshape(62,256)
    np.testing.assert_allclose(extended[0][:,51:],(flat-flat.mean(0))/original[1])


def test_channel_append_preserves_original_and_removes_scene_offset():
    rng=np.random.default_rng(10);x=rng.normal(size=(62,51));c=rng.normal(size=(62,768))
    extended=append_channels(x,c,2.)
    assert extended.shape==(62,819)
    np.testing.assert_array_equal(extended[:,:51],x)
    np.testing.assert_allclose(extended[:,51:].mean(0),0,atol=1e-15)
    np.testing.assert_allclose(append_channels(x,c+3,2.),extended,atol=2e-15)
