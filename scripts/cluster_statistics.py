"""Cluster resampling for multiple diagnostic starts from one source episode."""

import numpy as np


def cluster_bootstrap_weights(cluster_ids, replicates=10000, seed=42):
    """Sample clusters equally, retain all their rows, estimate a row-weighted mean.

    Each resample uses the same weights for all methods and their differences.
    Unequal cluster sizes remain unequal; this does not change the estimand to
    an equally weighted average of episode means.
    """
    ids = np.asarray(cluster_ids)
    if ids.ndim != 1 or len(ids) == 0:
        raise ValueError("Nonempty one-dimensional cluster IDs required")
    unique, inverse = np.unique(ids, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(unique), size=(replicates, len(unique)))
    counts = np.zeros((replicates, len(unique)), dtype=np.int32)
    np.add.at(counts, (np.arange(replicates)[:, None], draws), 1)
    weights = counts[:, inverse].astype(float)
    return weights / weights.sum(axis=1, keepdims=True)
