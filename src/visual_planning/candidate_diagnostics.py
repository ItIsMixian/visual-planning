"""Compare three cost vectors for one shared state/goal/action bank.

All inputs are costs (lower is better). Physical cost must be defined by the
experiment, independently of either encoder. No cross-state pooling is done.
"""
from __future__ import annotations

import numpy as np


def _ranks(values):
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def _spearman(left, right):
    left, right = _ranks(left), _ranks(right)
    if np.ptp(left) == 0 or np.ptp(right) == 0:
        return None  # Undefined correlation must not be reported as zero.
    return float(np.corrcoef(left, right)[0, 1])


def compare_candidate_costs(predicted, realized, physical):
    """Summarize an aligned candidate bank; caller must verify IDs/horizon/reset.

    Exact minimum ties are reported as mean/best/worst physical regret, avoiding
    an optimistic physical-label tie break. Regret is relative to this bank's
    best candidate, not a globally optimal action. Physical costs retain units.
    """
    vectors = [np.asarray(x, dtype=np.float64) for x in (predicted, realized, physical)]
    if any(x.ndim != 1 or x.size < 2 or not np.isfinite(x).all() for x in vectors):
        raise ValueError("Expected finite 1D cost vectors with at least two candidates")
    if len({x.shape for x in vectors}) != 1:
        raise ValueError("Candidate cost vectors must have matching shapes")
    predicted, realized, physical = vectors
    oracle = float(physical.min())

    def selected(cost):
        indices = np.flatnonzero(cost == cost.min())
        regret = physical[indices] - oracle
        return {
            "min_cost_candidate_indices": indices.tolist(),
            "tie_count": len(indices),
            "physical_regret_mean": float(regret.mean()),
            "physical_regret_best": float(regret.min()),
            "physical_regret_worst": float(regret.max()),
        }

    return {
        "candidate_count": len(physical),
        "predicted_vs_realized_spearman": _spearman(predicted, realized),
        "realized_vs_physical_spearman": _spearman(realized, physical),
        "predicted_vs_physical_spearman": _spearman(predicted, physical),
        "predicted_selection": selected(predicted),
        "realized_selection": selected(realized),
        "physical_best_in_bank": oracle,
        "physical_cost_range": float(np.ptp(physical)),
        "interpretation": "Descriptive diagnostic; does not establish encoder information loss.",
    }
