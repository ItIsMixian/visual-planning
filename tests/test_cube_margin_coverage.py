import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_cube_margin_coverage import aggregate


def test_uncovered_scenes_do_not_enter_conditional_denominator():
    r=aggregate([{'successful_candidates':0,'success':0},{'successful_candidates':31,'success':1}])
    assert r['coverage_rate']==.5 and r['success_given_coverage']==1
    assert r['random_expected_success']==.5
    assert aggregate([{'successful_candidates':0,'success':0}])['success_given_coverage'] is None
