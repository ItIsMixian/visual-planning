import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cube_state_readout import pool,fold_ids,ridge_family,predict


def test_spatial_pool_keeps_quadrant_order():
    f=np.zeros((1,16,16,384));f[:,:8,:8]=1;f[:,:8,8:]=2;f[:,8:,:8]=3;f[:,8:,8:]=4
    np.testing.assert_array_equal(pool(f,2).reshape(4,384)[:,0],[1,2,3,4]);assert pool(f,1)[0,0]==2.5


def test_episodes_never_split_and_seed_reproducible():
    episodes=[1,1,2,2,3,3,4,4];f=fold_ids(episodes,3,11)
    assert all(f[i]==f[i+1] for i in range(0,8,2));np.testing.assert_array_equal(f,fold_ids(episodes,3,11))


def test_ridge_recovers_linear_signal_and_same_head_accepts_shifted_features():
    rng=np.random.default_rng(3);x=rng.normal(size=(100,4));w=rng.normal(size=(4,3));y=x@w+2;m=ridge_family(x,y,[1e-8])[0]
    np.testing.assert_allclose(predict(x,m),y,atol=1e-6);assert np.linalg.norm(predict(x+1,m)-y)>1
