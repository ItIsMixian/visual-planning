"""From terminal costs to success, coverage, ranks and shortlist ceilings."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .statistics import Bootstrap, binary, rank_agreement, require

MODELS = {
    "PL": "lewm-pusht-diagnostic-002",
    "PC": "cjepa-pusht-diagnostic-001",
    "CL": "cube-v2-development-lewm-002",
    "CJ": "cube-v2-development-jepa-002",
    "TL": "lewm-tworooms-diagnostic-001",
}
STEPS = (5, 10, 15, 20, 25)
MEAN, ZERO = 60, 61


@dataclass
class Bank:
    scenes: np.ndarray
    sources: np.ndarray
    labels: np.ndarray
    costs: np.ndarray

    @classmethod
    def load(cls, archive, tag):
        scenes, sources, labels, costs = (
            archive[f"{tag}_{k}"] for k in ("id", "group", "y", "data")
        )
        n = len(scenes)
        require(
            scenes.shape == sources.shape == (n,) and len(set(scenes)) == n,
            f"{tag} scene IDs are incomplete or repeated",
        )
        require(
            labels.shape == (n, 62) and costs.shape == (n, 3, 62, len(STEPS)),
            f"{tag} expected 62 candidates per scene and five measurements",
        )
        require(np.isfinite(costs).all(), f"{tag} has nonfinite costs")
        np.testing.assert_allclose(costs[:, 0, :, 0], costs[:, 1, :, 0], rtol=2e-4, atol=2e-4)
        return cls(scenes, sources, binary(labels, tag), costs)

    @property
    def winners(self):
        return self.costs[:, :, :, -1].argmin(2)

    @property
    def outcomes(self):
        p, t, e = np.take_along_axis(self.labels, self.winners, axis=1).T
        return p, t, e, self.labels.max(axis=1)

    def decomposition(self, reference, bootstrap):
        p, t, e, upper = self.outcomes
        np.testing.assert_array_equal(
            [p.sum(), t.sum(), e.sum(), upper.sum()],
            [reference.P, reference["T"], reference.E, reference.upper],
        )
        result = bootstrap.paired(p, e)
        np.testing.assert_allclose(
            [result["lo"], result["hi"]], [reference.lo, reference.hi], atol=1e-7
        )
        best = self.winners[:, 0]
        terminal = self.costs[:, 0, :, -1]
        ties = (terminal == terminal.min(1, keepdims=True)).sum(1) > 1
        return dict(
            N=len(p),
            clusters=result["clusters"],
            P=p.sum(),
            T=t.sum(),
            E=e.sum(),
            U=upper.sum(),
            uncovered=len(p) - upper.sum(),
            prediction=(e - p).sum(),
            scoring=(upper - e).sum(),
            gains=result["gain"],
            losses=result["loss"],
            delta=result["delta"],
            low=result["lo"],
            high=result["hi"],
            picked_mean=(best == MEAN).sum(),
            picked_zero=(best == ZERO).sum(),
            terminal_ties=ties.sum(),
        )

    def shortlist(self, references):
        order = np.argsort(self.costs[:, 0, :, -1], axis=1, kind="stable")
        rows = np.arange(len(order))
        for k in (1, 3, 5, 10, 62):
            top = order[:, :k]
            possible = self.labels[rows[:, None], top].any(1).sum()
            replay = self.costs[rows[:, None], 2, top, -1]
            chosen = top[rows, replay.argmin(1)]
            require(possible == references.loc[k, "has_success"], f"Top {k} coverage differs")
            yield dict(
                K=k, n=len(rows), possible=possible, replay_rescore=self.labels[rows, chosen].sum()
            )

    def ranks(self, references, bootstrap):
        for pool, k in (("full", 62), ("without_mean_zero", 60)):
            predicted, teacher, replay = (self.costs[:, j, :k] for j in range(3))
            free = rank_agreement(predicted, replay)
            forced = rank_agreement(teacher, replay)
            for col, step in enumerate(STEPS):
                valid = np.isfinite(free[:, col]) & np.isfinite(forced[:, col])
                resample = bootstrap if valid.all() else Bootstrap.from_sources(self.sources[valid])
                p, t = free[valid, col], forced[valid, col]
                low, high = resample.interval(t - p, units=1)
                expected = references.loc[(pool, step), ["prediction", "teacher", "low", "high"]]
                np.testing.assert_allclose(
                    [p.mean(), t.mean(), low, high], expected.to_numpy(float), atol=1e-6
                )
                yield dict(
                    pool=pool,
                    step=step,
                    n=valid.sum(),
                    P=p.mean(),
                    T=t.mean(),
                    diff=(t - p).mean(),
                    low=low,
                    high=high,
                )


def contrasts(banks):
    for a, b in (("PL", "PC"), ("CL", "CJ")):
        left, right = banks[a], banks[b]
        for field in ("scenes", "sources", "labels"):
            np.testing.assert_array_equal(getattr(left, field), getattr(right, field))
        p1, _, e1, u1 = left.outcomes
        p2, _, e2, u2 = right.outcomes
        bootstrap = Bootstrap.from_sources(left.sources)
        for part, delta in (
            ("prediction", (e1 - p1) - (e2 - p2)),
            ("scoring", (u1 - e1) - (u2 - e2)),
        ):
            low, high = bootstrap.interval(delta)
            yield dict(a=a, b=b, part=part, delta_pp=100 * delta.mean(), lo=low, hi=high)


def analyze(data):
    summary = (
        pd.read_csv(data / "source-summary.csv")
        .set_index(["model", "k"], verify_integrity=True)
        .sort_index()
    )
    ranks = (
        pd.read_csv(data / "source-ranks.csv")
        .set_index(["model", "pool", "step"], verify_integrity=True)
        .sort_index()
    )
    with np.load(data / "costs.npz", allow_pickle=False) as archive:
        banks = {tag: Bank.load(archive, tag) for tag in MODELS}
    tables = {"decomposition": [], "ranks": [], "shortlist": []}
    for tag, bank in banks.items():
        name = MODELS[tag]
        bootstrap = Bootstrap.from_sources(bank.sources)
        row = bank.decomposition(summary.loc[(name, 62)], bootstrap)
        tables["decomposition"].append(dict(tag=tag, **row))
        tables["ranks"].extend(dict(tag=tag, **r) for r in bank.ranks(ranks.loc[name], bootstrap))
        tables["shortlist"].extend(dict(tag=tag, **r) for r in bank.shortlist(summary.loc[name]))
    tables["paired_models"] = list(contrasts(banks))
    return banks["PL"], tables
