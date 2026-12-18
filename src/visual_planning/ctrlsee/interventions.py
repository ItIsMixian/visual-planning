"""Verify frozen decisions, source isolation and the two physical criteria."""

import numpy as np
import pandas as pd

from .records import read
from .scoring import component_choices, pusher_choice
from .statistics import Bootstrap, require


def check_pusher(data, terms, bank):
    decisions = pd.read_csv(data / "pusher.csv").sort_values("scene")
    goals = pd.read_csv(terms / "displacements.csv").sort_values("scene")
    groups = bank.sources
    split = read(data / "pusher-fit.json")["split"]
    require(set(split["candidate_sources"]) == set(groups), "Wrong candidate sources")
    require(
        set(groups).isdisjoint(split["train"] + split["validation"])
        and set(split["train"]).isdisjoint(split["validation"]),
        "Pusher source overlap",
    )
    np.testing.assert_array_equal(decisions.scene, bank.scenes)
    np.testing.assert_array_equal(goals.scene, bank.scenes)
    np.testing.assert_array_equal(decisions.source, groups)
    np.testing.assert_array_equal(decisions.baseline, bank.winners[:, 0])
    np.testing.assert_array_equal(decisions.baseline_ok, bank.outcomes[0])
    with np.load(terms / "test-terms.npz", allow_pickle=False) as archive:
        targets = goals[["goal_dx", "goal_dy"]].to_numpy()
        picks = pusher_choice(bank.costs[:, 0, :, -1], archive["motion"], targets[:, None, :])[:, 0]
    np.testing.assert_array_equal(decisions.chosen, picks)
    np.testing.assert_array_equal(decisions.ok, bank.labels[np.arange(len(groups)), picks])
    result = Bootstrap.from_sources(groups).paired(decisions.baseline_ok, decisions.ok)
    return dict(method="pusher", mode="P", criterion="official", **result), picks


def color_controls(data, bank, picks):
    with np.load(data / "color-check.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["centroid"][:, 0], picks)
        for method in ("centroid", "edge"):
            chosen = archive[method]
            require(
                chosen.shape == (len(picks), 3) and ((chosen >= 0) & (chosen < 62)).all(),
                f"Invalid {method} choices",
            )
            hits = np.take_along_axis(bank.labels, chosen, axis=1)
            if method == "edge":
                np.testing.assert_array_equal(hits, archive["edge_hits"])
            original, red, swapped = hits.sum(0)
            yield dict(method=method, original=original, red=red, swapped=swapped)


def verify_components(data, terms, expected_sources):
    scores = pd.read_csv(data / "weights.csv")
    fit = read(data / "weights-fit.json")
    weights = np.array(fit["weights"])
    require(
        weights.shape == (4,) and np.isclose(weights.sum(), 4) and min(weights) >= 0,
        "Invalid component weights",
    )
    require(
        set(scores.source).isdisjoint(fit["fit_sources"] + fit["cal_sources"])
        and set(fit["fit_sources"]).isdisjoint(fit["cal_sources"]),
        "Component source overlap",
    )
    require(len(scores) == 420 and scores.source.nunique() == 21, "Wrong held-out sample")
    comparisons, controls = [], []
    with np.load(terms / "test-terms.npz", allow_pickle=False) as archive:
        for mode in ("E", "P"):
            picks = component_choices(archive[mode], archive[mode + "_native"], weights)
            for criterion in ("block", "official"):
                rows = scores[
                    (scores["mode"] == mode) & (scores.criterion == criterion)
                ].sort_values("scene")
                np.testing.assert_array_equal(rows.scene, np.arange(105))
                np.testing.assert_array_equal(rows.source, expected_sources)
                for method, chosen in picks.items():
                    np.testing.assert_array_equal(
                        archive[criterion][np.arange(105), chosen], rows[method]
                    )
                bootstrap = Bootstrap.from_sources(rows.source)
                for method in ("component", "visual_only", "previous_total", "shuffled"):
                    stats = bootstrap.paired(rows.original, rows[method])
                    comparisons.append(dict(method=method, mode=mode, criterion=criterion, **stats))
                controls.append(
                    dict(mode=mode, criterion=criterion, random_group_mean=rows.random_mean.sum())
                )
    return comparisons, controls


def analyze(data, terms, bank, sources):
    pusher, picks = check_pusher(data, terms, bank)
    comparisons, controls = verify_components(data, terms, sources)
    return {
        "interventions": [pusher, *comparisons],
        "random_controls": controls,
        "colors": list(color_controls(data, bank, picks)),
    }
