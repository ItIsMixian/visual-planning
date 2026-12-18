"""Proposal exchange and final-mean duels on the same held-out starts."""

import numpy as np
import pandas as pd

from .records import read
from .statistics import Bootstrap, binary, require

CELLS = ("LL", "LC", "CL", "CC")


def exchange(frame):
    require(len(frame) == 420, "Expected four banks at each of 105 starts")

    def matrix(field):
        table = frame.pivot(index="scene", columns="pair", values=field).sort_index()
        np.testing.assert_array_equal(table.index, np.arange(105))
        return table[list(CELLS)].to_numpy()

    ids = matrix("src")
    sources = ids[:, 0]
    require(
        (ids == sources[:, None]).all() and len(set(sources)) == 21, "Inconsistent swap sources"
    )
    left, right, coverage = (binary(matrix(k), k) for k in ("lewm", "cjepa", "available"))
    require(((left <= coverage) & (right <= coverage)).all(), "A winner is absent from its bank")
    gap = right - left
    np.testing.assert_array_equal(gap, matrix("gap"))
    table = [
        dict(
            bank=name,
            covered=coverage[:, j].sum(),
            lewm=left[:, j].sum(),
            cjepa=right[:, j].sum(),
            gap=gap[:, j].sum(),
        )
        for j, name in enumerate(CELLS)
    ]
    given_l = gap[:, 1] - gap[:, 0]
    given_c = gap[:, 3] - gap[:, 2]
    effects = {
        "given_L": given_l,
        "given_C": given_c,
        "mean": (given_l + given_c) / 2,
        "both": gap[:, 3] - gap[:, 0],
    }
    intervals = []
    bootstrap = Bootstrap.from_sources(sources)
    for label, delta in effects.items():
        low, high = bootstrap.interval(delta)
        intervals.append(
            dict(change=label, scenes=delta.sum(), pp=100 * delta.mean(), lo=low, hi=high)
        )
    return sources, {"exchange": table, "exchange_effect": intervals}


def duel_hits(rows):
    hits = {}
    for mode in "PTE":
        choose_own = rows[mode + "_own"] < rows[mode + "_other"]
        np.testing.assert_array_equal(choose_own, rows[mode])
        hits[mode] = np.where(choose_own, rows.own_success, rows.other_success).astype(int)
    np.testing.assert_array_equal(hits["T"], hits["E"])
    return hits


def check_poses(examples, left, right, velocity):
    for example in examples:
        scene = example["scene"]
        require(scene in left.index, "Expected one successful and one unsuccessful plan")
        a, b = left.loc[scene], right.loc[scene]
        require(example["good"] == int(b.own_success), "Invalid replay label")
        np.testing.assert_array_equal(
            [1 - a.P, 1 - a.E, b.P, b.E, velocity.loc[scene, "own"]], example["picks"]
        )
        poses = np.asarray(example["traces"])
        require(poses.shape == (2, 26, 5), "Unexpected replay length")
        np.testing.assert_array_equal(poses[0, 0], poses[1, 0])
        error = poses[:, -1] - np.asarray(example["goal"])
        angle = np.abs(np.angle(np.exp(1j * error[:, 4])))
        success = (np.linalg.norm(error[:, :4], axis=1) < 20) & (angle < np.pi / 9)
        require(success.sum() == 1 and success[example["good"]], "Inconsistent endpoint pose")


def check_terminal(data):
    check = pd.read_csv(data / "terminal-check.csv").sort_values("scene")
    np.testing.assert_array_equal(check.scene, np.arange(105))
    np.testing.assert_array_equal(check.ref_pick, check.new_pick)
    for model in "LC":
        np.testing.assert_allclose(
            check["ref_" + model], check["new_" + model], rtol=0.0002, atol=0.0002
        )
    require(read(data / "failed-check.json")["excluded"] is True, "Invalid run included")


def analyze(data):
    sources, tables = exchange(pd.read_csv(data / "swap.csv"))
    duel = pd.read_csv(data / "pairs.csv")
    velocity = pd.read_csv(data / "velocity.csv")
    require(len(duel) == 210 and len(velocity) == 630, "Incomplete duel records")
    left, right = (
        duel[duel.model == name].set_index("scene").sort_index() for name in ("lewm", "cjepa")
    )
    for rows in (left, right):
        np.testing.assert_array_equal(rows.index, np.arange(len(sources)))
        np.testing.assert_array_equal(rows.source, sources)
    np.testing.assert_array_equal(left.own_success, right.other_success)
    np.testing.assert_array_equal(right.own_success, left.other_success)
    mixed = left.index[left.own_success != left.other_success]
    require(len(mixed) == 41, "Expected 41 mixed outcomes")
    bootstrap = Bootstrap.from_sources(sources[mixed])
    tables.update(pairs=[], velocity_effect=[])
    hits = {"LeWM": duel_hits(left), "C-JEPA": duel_hits(right)}
    for name, decisions in hits.items():
        stats = bootstrap.paired(decisions["P"][mixed], decisions["E"][mixed])
        tables["pairs"].append(dict(model=name, **stats))
    by_rule = velocity.set_index(["mode", "rule", "scene"], verify_integrity=True).sort_index()
    for mode in ("E", "P", "T"):
        native = by_rule.loc[(mode, "native")]
        adjusted = by_rule.loc[(mode, "zero_velocity")]
        for rows in (native, adjusted):
            np.testing.assert_array_equal(rows.index, right.index)
            np.testing.assert_array_equal(rows.source, sources)
            np.testing.assert_array_equal(
                rows.hit, np.where(rows.own, right.own_success, right.other_success)
            )
        np.testing.assert_array_equal(native.own, right[mode])
        if mode in ("E", "P"):
            stats = bootstrap.paired(hits["C-JEPA"][mode][mixed], adjusted.loc[mixed, "hit"])
            tables["velocity_effect"].append(dict(mode=mode, **stats))
        if mode == "E":
            check_poses(read(data / "examples.json"), left.loc[mixed], right.loc[mixed], adjusted)
    check_terminal(data)
    return sources, tables
