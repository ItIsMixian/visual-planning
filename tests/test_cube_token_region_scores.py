import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cube_token_region_scores import patch_weights,region_costs


def test_fractional_area_preserved_despite_grid_alignment():
    a=patch_weights((73,81,137,145));b=patch_weights((0,0,64,64))
    assert np.isclose(a.sum(),64**2/14**2) and np.isclose(a.sum(),b.sum())
    assert np.all((a>=0)&(a<=1))


def test_constant_cost_invariant_to_region():
    f=np.ones((63,1,16,16,384),np.float32);f[0]=0
    out,c=region_costs(f,(73,81,137,145),(0,0,64,64))
    for v in out.values():np.testing.assert_allclose(v,384)


def test_axis_orientation_and_invalid_shape():
    w=patch_weights((0,14,14,28));assert w[1,0]==1 and w.sum()==1
    with pytest.raises(ValueError):region_costs(np.zeros((63,384)),(0,0,64,64),(128,128,192,192))
