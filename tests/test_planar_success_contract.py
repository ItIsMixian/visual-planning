"""Prevent accidental reuse of Cube's physical success definition."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('planar', Path(__file__).parents[1]/'scripts/diagnose_lewm_planar.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_pusht_counts_pusher_and_wraps_orientation():
    goal = np.zeros(7)
    state = goal.copy(); state[0] = 21
    assert not module.physical('pusht', state, goal)['success']
    state[0] = 0; state[4] = 2*np.pi-.01
    assert module.physical('pusht', state, goal)['success']
    state[4] = np.pi
    assert not module.physical('pusht', state, goal)['success']


def test_tworoom_threshold_is_strict_native_pixels():
    assert module.physical('tworooms', np.array([15.99,0]), np.zeros(2))['success']
    assert not module.physical('tworooms', np.array([16.,0]), np.zeros(2))['success']
