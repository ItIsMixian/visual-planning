"""Focused guards for v2 reset ordering and strict comparison."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('cube_replay_state',Path(__file__).parents[1]/'scripts/cube_replay_state.py')
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_reset_discards_prior_control_and_applied_forces():
    d=SimpleNamespace(**{k:np.full(3,99.) for k in mod.STATE_FIELDS},time=42.)
    e=SimpleNamespace(_data=d,_model=object(),_reset_next_step=True)
    events=[]
    e.set_target_pos=lambda *x:events.append('target')
    e.compute_ob_info=lambda: {'fresh':True}
    e.post_step=lambda:events.append('post')
    def reset(m,data): events.append('reset')
    def forward(m,data):
        events.append('forward')
        for k in ('ctrl','act','qacc','qacc_warmstart','qfrc_applied','xfrc_applied'):
            assert np.array_equal(getattr(data,k),np.zeros(3))
        data.qacc[:]=7
        data.qacc_warmstart[:]=8
    mj=SimpleNamespace(mj_resetData=reset,mj_forward=forward,mj_rnePostConstraint=lambda *x:events.append('contact'))
    mod.reset_canonical(e,np.arange(3.),np.arange(3.)+4,[1,2,3],[1,0,0,0],mj)
    assert events==['reset','target','forward','contact','post']
    assert np.all(d.qacc==7) and np.all(d.qacc_warmstart==0)
    assert d.time==0 and not e._reset_next_step
    assert np.array_equal(e._prev_qpos,d.qpos) and e._prev_qpos is not d.qpos


def test_bitwise_check_does_not_allow_signed_zero_or_small_drift():
    a={'state':np.array([0.,1.]),'pixels':np.zeros((2,2,3),np.uint8)}
    mod.assert_bitwise_equal(a,{k:v.copy() for k,v in a.items()})
    for value in (-0.,1e-15):
        b={k:v.copy() for k,v in a.items()};b['state'][0]=value
        with pytest.raises(AssertionError,match='state'):mod.assert_bitwise_equal(a,b)
    b={k:v.copy() for k,v in a.items()};b['pixels'][0,0,0]=1
    with pytest.raises(AssertionError,match='pixels'):mod.assert_bitwise_equal(a,b)
