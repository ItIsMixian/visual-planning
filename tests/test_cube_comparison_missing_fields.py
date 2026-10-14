import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from compare_cube_replays import shared_state_delta

def test_missing_legacy_field_is_explicit_and_shared_delta_exact():
    delta,missing=shared_state_delta({"cube_pos":[1.,2.,3.],"effector_yaw":[.2]}, {"cube_pos":[.5,2.,4.]})
    assert delta=={"cube_pos":[.5,0.,-1.]}
    assert missing==["effector_yaw"]

def test_complete_record_keeps_all_fields():
    delta,missing=shared_state_delta({"effector_yaw":[.2]}, {"effector_yaw":[.2]})
    assert delta=={"effector_yaw":[0.]} and missing==[]
