import numpy as np
import pytest
from analyze_ranking import auroc
from compare_checkpoints import compare


def test_auroc_matches_pairwise_definition_with_ties():
    rng = np.random.default_rng(0)
    cost = rng.integers(0, 6, 62).astype(float)
    success = rng.random(62) < 0.4
    delta = cost[~success][:, None] - cost[success][None]
    assert auroc(cost, success) == pytest.approx(((delta > 0) + 0.5 * (delta == 0)).mean())


def row(p, e, covered=True):
    group = (
        "P_success"
        if p
        else "no_success_candidate"
        if not covered
        else "P_fail_E_success"
        if e
        else "both_fail_with_coverage"
    )
    success = dict(P=float(p), T=float(p), E=float(e))
    return dict(group=group, coverage=covered, tie_success=success, selected_success=success)


def test_compare_is_paired_by_scene():
    control = {1: row(1, 1), 2: row(0, 0), 3: row(0, 1), 4: row(0, 0, covered=False)}
    treated = {4: row(0, 0, covered=False), 3: row(1, 1), 2: row(0, 1), 1: row(1, 0)}
    result = compare(dict(a=treated, b=control), [("a", "b")])
    assert result["pairs"]["a - b"]["P"]["mean"] == 0.25
    assert result["pairs"]["a - b"]["E"]["mean"] == 0.0
    assert result["arms"]["b"]["groups"] == dict(
        P_success=1, no_success_candidate=1, P_fail_E_success=1, both_fail_with_coverage=1
    )
    assert (result["arms"]["a"]["covered_scenes_E_wrong"], result["arms"]["b"]["covered_scenes_E_wrong"]) == (1, 1)


def test_compare_rejects_different_scenes():
    with pytest.raises(AssertionError):
        compare(dict(a={1: row(1, 1)}, b={2: row(1, 1)}), [("a", "b")])
