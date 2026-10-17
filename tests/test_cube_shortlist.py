import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_cube_shortlist import topk,any_success


def test_cutoff_tie_probability_and_full_coverage():
    costs=np.array([0.,1.,1.,1.]);labels=np.array([False,True,False,False])
    assert np.isclose(topk(costs,labels,2),1/3)
    assert np.isclose(topk(costs,labels,3),2/3)
    assert topk(costs,labels,4)==1


def test_all_ties_equal_random_and_no_success():
    labels=np.array([True,True,False,False])
    assert topk(np.zeros(4),labels,2)==any_success(4,2,2)
    assert topk(np.zeros(4),np.zeros(4,dtype=bool),4)==0
