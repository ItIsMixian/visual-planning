import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_cube_calibration_overlap import margin,overlap


def test_ties_and_margin_shift_invariance():
    assert margin(np.array([1.,1.,4.]))==0
    assert margin(np.array([1.,2.,4.]))==margin(np.array([11.,12.,14.]))


def test_overlap_uses_scene_identity():
    assert overlap({'a':{1,4},'b':{4,9}},['a','b'])==[[2,1],[1,2]]
