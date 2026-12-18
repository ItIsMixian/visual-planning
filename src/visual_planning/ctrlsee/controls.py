"""Rebuild individual controls from precomputed positions and proposal banks."""

import numpy as np
import pandas as pd

from .scoring import pusher_choice
from .statistics import require

MEAN_SLOT = 32
SCORERS = ("lewm", "cjepa", "shared")


def exchange_cell(scene, bank, donor, pair):
    """Keep all draws and the zero plan fixed. Exchange only the final CEM mean."""
    require(bank["src"] == donor["src"], "Mismatched source episodes")

    def mix(key):
        values = bank[key].copy()
        require(values.shape == (34,), f"Expected 34 entries for {key}")
        values[MEAN_SLOT] = donor[key][MEAN_SLOT]
        return values

    hits = mix("official")
    row = dict(scene=scene, src=int(bank["src"]), pair=pair, available=int(hits.any()))
    for model in SCORERS:
        costs = mix(model)
        require(np.isfinite(costs).all(), "Invalid proposal scores")
        winner = costs.argmin()
        row[model] = int(hits[winner])
        row[model + "_mean"] = int(winner == MEAN_SLOT)
    row["gap"] = row["cjepa"] - row["lewm"]
    row["gain"] = row["shared"] - row["cjepa"]
    return row


def rebuild_exchange(inputs, folder, scene_count):
    rows = []
    for scene in range(scene_count):
        banks = {}
        for code, name in (("L", "lewm"), ("C", "cjepa")):
            with np.load(inputs(folder / name / f"{scene:03d}.npz"), allow_pickle=False) as archive:
                banks[code] = {k: archive[k] for k in ("src", "plans", "official", *SCORERS)}
        # Plans 0, 1 and 33 are reference actions shared by both generators.
        for key in ("plans", "official", *SCORERS):
            left, right = (bank[key][[0, 1, 33]] for bank in banks.values())
            np.testing.assert_allclose(left, right, rtol=1e-4, atol=1e-3)
        for a, bank in banks.items():
            for b, donor in banks.items():
                rows.append(exchange_cell(scene, bank, donor, a + b))
    rebuilt = pd.DataFrame(rows)
    reference = pd.read_csv(inputs(folder / "cells.csv"))
    pd.testing.assert_frame_equal(rebuilt, reference, check_exact=True)
    return rebuilt


def rebuild_colors(banks, motion, inputs, points, reference):
    with (
        np.load(inputs, allow_pickle=False) as records,
        np.load(points, allow_pickle=False) as predictions,
    ):
        starts = records["bank"]
        ids, positions = predictions["ids"], predictions["pos"]
        first, last = np.searchsorted(ids, starts), np.searchsorted(ids, starts + 25)
        np.testing.assert_array_equal(ids[first], starts)
        np.testing.assert_array_equal(ids[last], starts + 25)
        goals = positions[last] - positions[first]
        native = banks["PL_data"][:, 0, :, -1]
        np.testing.assert_allclose(native, records["cost"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(motion, records["end"], rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(banks["PL_group"], records["group"])
        np.testing.assert_array_equal(banks["PL_y"], records["ok"])
        chosen = pusher_choice(native, motion, goals)
        centroid = records["old_picks"]
    hits = np.take_along_axis(banks["PL_y"], chosen, axis=1).astype(int)
    with np.load(reference, allow_pickle=False) as original:
        np.testing.assert_array_equal(chosen, original["picks"])
        np.testing.assert_array_equal(centroid, original["old"])
        np.testing.assert_array_equal(hits, original["success"])
    return dict(centroid=centroid, edge=chosen, edge_hits=hits)
