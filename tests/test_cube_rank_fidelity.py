import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_cube_rank_fidelity import paired_summary


def test_paired_zero_effect_and_joint_missing_handling():
    x=np.array([.2,.5,.9,np.nan]);y=np.array([.2,.5,.9,.3])
    r=paired_summary(x,y,bootstrap=100)
    assert r['paired_scenes']==3 and r['undefined']==1
    assert r['delta']==0 and r['delta_ci95']==[0,0]


def test_reversed_order_correlation_effect_and_pairing_guard():
    r=paired_summary([1,1,1],[-1,-1,-1],bootstrap=100)
    assert r['delta']==-2 and r['delta_ci95']==[-2,-2]
    with pytest.raises(ValueError):paired_summary([1,2],[1])
