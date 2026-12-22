import numpy as np
from cluster_statistics import cluster_bootstrap_weights


def test_repeated_starts_remain_one_cluster():
    w = cluster_bootstrap_weights([0] * 50 + [1] * 50, replicates=1000)
    np.testing.assert_allclose(w.sum(1), 1)
    np.testing.assert_array_equal(w[:, 0], w[:, 49])
    values = np.r_[np.zeros(50), np.ones(50)]
    np.testing.assert_allclose(np.quantile(w @ values, [0.025, 0.975]), [0, 1], atol=1e-15)


def test_pairing_and_unequal_cluster_sizes_are_preserved():
    w = cluster_bootstrap_weights([0, 0, 1], replicates=1000)
    assert set(np.round(w @ np.array([0.0, 0.0, 1.0]), 8)) == {0.0, round(1 / 3, 8), 1.0}
    a = np.array([1.0, 0.0, 1.0])
    b = 1 - a
    np.testing.assert_allclose(w @ (a - b), w @ a - w @ b, atol=1e-15)
