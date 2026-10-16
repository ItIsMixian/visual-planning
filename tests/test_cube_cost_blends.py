import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_cube_cost_blends import choose_alpha,crossfit


def test_tie_prefers_smaller_sorted_alpha():
    assert choose_alpha([[0,1],[1,0]])==0


def test_fold_selection_excludes_own_test_outcomes():
    x=np.array([[0,1],[0,1],[1,0],[1,0]])
    p,c=crossfit(x,[0,0,1,1]);assert c=={0:0,1:1} and np.array_equal(p,np.zeros(4))
    x[:2]=[1,0];_,changed=crossfit(x,[0,0,1,1]);assert changed[0]==c[0]
