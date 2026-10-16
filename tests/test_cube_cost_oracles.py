import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_cube_cost_oracles import replacements
from cube_token_region_scores import patch_weights


def test_equal_prediction_and_actual_leave_all_costs_unchanged():
    p=np.random.default_rng(42).random((62,16,16));w=patch_weights((70,80,134,144));v=patch_weights((0,0,64,64));r=replacements(p,p,w,v)
    for x in r.values():np.testing.assert_allclose(x,p.mean((1,2)),rtol=1e-14,atol=1e-14)


def test_complement_identity_is_about_costs_not_successes():
    rng=np.random.default_rng(42);p=rng.random((62,16,16));e=rng.random((62,16,16));w=patch_weights((70,80,134,144));v=patch_weights((0,0,64,64));r=replacements(p,e,w,v)
    np.testing.assert_allclose(r['true_goal']+r['true_outside_goal'],r['P']+r['E'])
    np.testing.assert_allclose(r['true_goal'],r['P']+((e-p)*w).mean((1,2)))
    assert all((x>=0).all() for x in r.values())
