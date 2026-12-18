"""Scene-weighted inference with paired resampling of whole source episodes."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

SEED = 3072
DRAWS = 10_000


def require(condition, message):
    """Checks on experiment inputs must stay active under python -O."""
    if not condition:
        raise ValueError(message)


def binary(values, name):
    values = np.asarray(values)
    require(np.isin(values, (0, 1)).all(), f"{name} must be binary")
    return values.astype(int)


@dataclass
class Bootstrap:
    """Reuse a draw matrix across paired contrasts on the same ordered rows."""

    index: np.ndarray
    counts: np.ndarray
    sizes: np.ndarray

    @classmethod
    def from_sources(cls, sources, draws=DRAWS, seed=SEED):
        sources = np.asarray(sources)
        require(sources.ndim == 1 and sources.size, "Expected nonempty source IDs")
        unique, index = np.unique(sources, return_inverse=True)
        n = len(unique)
        # Preserve the original multinomial stream and unequal episode sizes.
        counts = np.random.default_rng(seed).multinomial(n, np.ones(n) / n, draws)
        return cls(index, counts, counts @ np.bincount(index))

    def interval(self, values, units=100):
        values = np.asarray(values, float)
        require(
            values.shape == self.index.shape and np.isfinite(values).all(),
            "One finite value is required per scene",
        )
        sums = np.bincount(self.index, weights=values)
        return np.percentile(units * (self.counts @ sums) / self.sizes, [2.5, 97.5])

    def paired(self, before, after):
        before = binary(before, "Baseline")
        after = binary(after, "Intervention")
        require(before.shape == after.shape, "Mismatched paired rows")
        change = after - before
        low, high = self.interval(change)
        return dict(
            n=len(change),
            clusters=self.counts.shape[1],
            before=before.sum(),
            after=after.sum(),
            gain=(change == 1).sum(),
            loss=(change == -1).sum(),
            delta=100 * change.mean(),
            lo=low,
            hi=high,
        )


def rank_agreement(left, right):
    """Spearman over candidates per scene and time. Constant ranks are undefined."""
    a = rankdata(left, axis=1)
    b = rankdata(right, axis=1)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(1), norm, out=np.full_like(norm, np.nan), where=norm > 0)
