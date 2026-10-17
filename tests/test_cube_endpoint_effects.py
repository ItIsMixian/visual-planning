import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_cube_endpoint_effects import measure


def test_tied_choice_averages_distance_without_oracle_selection():
    assert measure(np.array([0.,0.,1.]),np.array([.125,.375,0.]),np.array([True,False,True]))==(.25,.5)

