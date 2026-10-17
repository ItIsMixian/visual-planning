import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_cube_sealed import select_eligible


def test_selection_uses_only_fixed_initial_eligibility_and_order():
    rows=[dict(scene=i,initial_goal_distance_m=d,outcome='ignored') for i,d in enumerate([.04,.1,.2,.3])]
    assert [r['scene'] for r in select_eligible(rows,2)]==[1,2]
    with pytest.raises(ValueError):select_eligible(rows,4)
