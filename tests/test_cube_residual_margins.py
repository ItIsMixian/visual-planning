import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_cube_residual_margins import pair_margin


def test_correct_direction_is_not_enough_to_cross_margin():
    r=pair_margin(np.array([0.,3.]),np.array([0.,-4.]),np.array([0.,-1.]))
    assert r['changed'] and r['direction_correct'] and not r['crosses_margin']
    assert r['gain_ratio']==.25


def test_exact_true_correction_crosses_strict_changed_pair():
    d=np.array([0.,-4.]);r=pair_margin(np.array([0.,3.]),d,d)
    assert r['crosses_margin'] and r['gain_ratio']==1


def test_ties_are_explicit():
    r=pair_margin(np.zeros(2),np.array([0.,-1.]),np.zeros(2))
    assert r['baseline_ties']==2 and not r['crosses_margin']
