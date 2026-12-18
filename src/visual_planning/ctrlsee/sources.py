"""Build the portable inputs from private, read-only experiment outputs."""

from pathlib import Path

import numpy as np
import pandas as pd

from .archives import read_banks, read_components
from .controls import rebuild_colors, rebuild_exchange
from .records import read, save, sha
from .statistics import require


def export_weights(source, data, groups):
    folder = "cross-task-component-score-001"
    test = pd.read_csv(source(f"{folder}/test-scenes.csv"))
    columns = [
        "scene",
        "source",
        "mode",
        "criterion",
        "original",
        "component",
        "visual_only",
        "shuffled",
        "previous_total",
        "random_mean",
    ]
    test[columns].to_csv(data / "weights.csv", index=False)
    weights = read(source(f"{folder}/weights.json"))["PushT-C-JEPA"]
    fit = read(source(f"{folder}/status.json"))["completed"]["PushT-C-JEPA"]
    require(
        fit["replay_gate"] and fit["fit"] == 179 and fit["cal"] == 121, "Unverified fitting run"
    )
    splits = read(source("cross-task-remedy-calibration-001/groups.json"))["PushT"]
    train, cal, heldout = set(splits["fitting"]), set(splits["calibration"]), set(test.source)
    require(
        train.isdisjoint(cal) and train | cal == set(groups) and (train | cal).isdisjoint(heldout),
        "Invalid component splits",
    )
    require((len(train), len(cal), len(heldout)) == (84, 57, 21), "Unexpected split sizes")
    save(
        data / "weights-fit.json",
        dict(
            weights=weights[0],
            fit_sources=sorted(train),
            cal_sources=sorted(cal),
            max_diff=fit["max_cost_delta"],
            group_sizes=fit["group_sizes"],
        ),
    )
    return np.asarray(weights), test


def export_pusher(source, data, terms):
    folder = "pusht-action-visual-displacement-001"
    path = source(f"{folder}/selection.csv")
    table = pd.read_csv(path, dtype=str)
    table[["scene", "source", "baseline", "chosen", "baseline_ok", "ok"]].to_csv(
        data / "pusher.csv", index=False
    )
    table[["scene", "goal_dx", "goal_dy"]].to_csv(terms / "displacements.csv", index=False)
    split = read(source(f"{folder}/split.json"))
    result = read(source(f"{folder}/result.json"))
    save(
        data / "pusher-fit.json",
        dict(split=split, train_pairs=result["train_pairs"], val_pairs=result["val_pairs"]),
    )
    return path


def export_duels(source, data, examples):
    folder = "pusht-duel-score-factorial-002"
    pairs = pd.read_csv(source(f"{folder}/duel.csv"), dtype=str)
    pairs.to_csv(data / "pairs.csv", index=False)
    actions = pd.read_csv(source(f"{folder}/all-actions.csv"), dtype=str)
    require(len(actions) == 105 * 3 * 4, "Incomplete velocity ablation")
    costs = actions[["lewm_action_cost", "cjepa_action_cost"]].to_numpy(float)
    require(np.isfinite(costs).all() and (costs[:, 0] != costs[:, 1]).all(), "Invalid duel costs")
    np.testing.assert_array_equal(costs.argmin(1), actions.own.astype(int))
    selected = actions.rule.isin(["native", "zero_velocity"])
    actions.loc[selected, ["scene", "mode", "rule", "source", "hit", "own"]].to_csv(
        data / "velocity.csv", index=False
    )
    shared = actions[(actions["mode"] == "P") & (actions.rule == "shared")]
    prior = pd.read_csv(source("pusht-own-plan-duel-001/clean-scenes.csv"), dtype=str)
    merged = shared.merge(prior, on=["scene", "source"], validate="one_to_one")
    columns = {
        "scene": "scene",
        "shared": "ref_pick",
        "own": "new_pick",
        "shared_cost_L": "ref_L",
        "shared_cost_C": "ref_C",
        "lewm_action_cost": "new_L",
        "cjepa_action_cost": "new_C",
    }
    merged[list(columns)].rename(columns=columns).to_csv(data / "terminal-check.csv", index=False)
    error = read(source("pusht-duel-score-factorial-001/mechanism-status.json"))["error"]
    require("39 / 105" in error, "Unknown earlier diagnostic error")
    save(
        data / "failed-check.json",
        dict(
            check="C-JEPA shared P decision at 105 starts, development of the velocity ablation",
            mismatches=39,
            excluded=True,
        ),
    )
    records = read(source(examples))
    require(len(records) == 41, "Incomplete example archive")
    selected = [record for record in records if record["scene"] in (36, 60, 62)]
    require(len(selected) == 3, "Missing example poses")
    save(data / "examples.json", selected)


def export_components(source, data, terms, groups, test, motion):
    weights, decisions = export_weights(source, data, groups)
    selection = export_pusher(source, data, terms)
    basis = source("cross-task-component-score-001/PushT-C-JEPA-axes.npy")
    protocol_file = source("heldout-three-task-001/pusht_val_protocol.json")
    scores = read_components(source(test), basis, protocol_file, weights, decisions)
    np.savez_compressed(terms / "test-terms.npz", motion=motion, **scores)
    return basis, selection


def export_colors(source, banks, motion, data):
    edge = "pusht-action-vision-edges-001"
    inputs = source("pusht-action-vision-cnn-001/inputs.npz")
    expected = read(source(f"{edge}/result.json"))["hashes"]["inputs.npz"]
    require(sha(inputs) == expected, "Input file differs from the one used in the edge run")
    colors = rebuild_colors(
        banks, motion, inputs, source(f"{edge}/audit-points.npz"), source(f"{edge}/choices.npz")
    )
    np.savez_compressed(data / "color-check.npz", **colors)


def rebuild(runs, cube, examples, test, out, info):
    runs = runs.resolve()
    data, terms = out / "data", out / "terms"
    data.mkdir()
    terms.mkdir()

    def source(name):
        path = runs / name if isinstance(name, str) else Path(name).resolve()
        key = path.relative_to(runs).as_posix() if path.is_relative_to(runs) else path.name
        info["inputs"][key] = sha(path)
        return path

    groups = read(source("heldout-three-task-001/development_original_episode_groups.json"))[
        "original_ids"
    ]
    protocol = read(source("four-cell-diagnostics-001/results.json"))["protocols"]["tworooms"]
    require(
        len({row["episode"] for row in protocol["scenes"]}) == 274
        and len(protocol["excluded_initial_success"]) == 26,
        "Unexpected TwoRooms exclusions",
    )
    evidence = source("four-cell-diagnostics-001/evidence.zip")
    geometry = "cross-task-action-geometry-001"
    banks, motion = read_banks(
        evidence, source(cube), groups, source(f"{geometry}/shortlist-scenes.csv")
    )
    np.savez_compressed(data / "costs.npz", **banks)
    for original, dest in (("shortlist", "source-summary"), ("rank-summary", "source-ranks")):
        (data / f"{dest}.csv").write_bytes(source(f"{geometry}/{original}.csv").read_bytes())

    basis, selection = export_components(source, data, terms, groups, test, motion)
    wanted = {evidence.name, basis.name, test.name, selection.name}
    save(
        terms / "term-inputs.json",
        {Path(k).name: v for k, v in info["inputs"].items() if Path(k).name in wanted},
    )

    export_colors(source, banks, motion, data)
    cells = rebuild_exchange(source, runs / "pusht-clean-mean-swap-001", scene_count=105)
    cells.to_csv(data / "swap.csv", index=False)
    export_duels(source, data, examples)
    save(data / "input-sha256.json", info["inputs"])
    save(data / "checksums.json", {path.name: sha(path) for path in sorted(data.iterdir())})
    info["outputs"] = {
        f.relative_to(out).as_posix(): sha(f)
        for folder in (data, terms)
        for f in sorted(folder.iterdir())
    }
