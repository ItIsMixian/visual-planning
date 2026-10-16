import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from analyze_cube_e_ranking import rank_metrics,analyze

def test_mixed_minimum_tie_is_not_forced_to_success_or_failure():
 r=rank_metrics([0.,0.,1.],[True,False,True])
 assert r["success"]==.5 and r["mixed_label_tie"]
 assert r["ties"]==[0,1] and r["best_success_rank"]==[1,2]
 assert r["failure_success_inversion"]==.75

def test_no_coverage_is_not_a_ranking_failure():
 r=rank_metrics([0.,1.],[False,False])
 assert not r["coverage"] and r["best_success_rank"] is None

def test_ranking_is_invariant_to_positive_affine_scale():
 a=np.array([2.,1.,3.]);labels=[True,False,True]
 assert rank_metrics(a,labels)==rank_metrics(a*37+11,labels)

def test_pairing_rejects_different_labels():
 def row(labels):return {1:{"cost":np.array([0.,1.]),"labels":np.array(labels),"meta":{"row":7,"action_sha256":"same"},"metrics":rank_metrics([0.,1.],labels)}}
 with pytest.raises(AssertionError):analyze(row([True,False]),row([False,True]))
