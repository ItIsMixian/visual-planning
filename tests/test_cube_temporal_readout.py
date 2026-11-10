import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_cube_temporal_readouts import slice_horizon


def test_time_step_alignment_and_grid_mismatch_rejection():
    steps=[5,10,15,20,25]
    z={'steps':np.array(steps),'E':np.zeros((62,5,1536)),'P':np.zeros((62,5,1536)),'xyz':np.zeros((62,5,3)),'initial_xyz':np.zeros((62,3))}
    for i,step in enumerate(steps):
        z['E'][:,i]=step;z['P'][:,i]=-step;z['xyz'][:,i]=step/100
    for step in steps:
        result=slice_horizon(z,steps,step)
        assert (result['E_spatial2']==step).all() and (result['P_spatial2']==-step).all()
        assert (result['xyz']==step/100).all()
    z['steps']=z['steps'][::-1]
    with pytest.raises(AssertionError):slice_horizon(z,steps,5)
