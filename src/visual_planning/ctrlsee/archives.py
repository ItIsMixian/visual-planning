"""Read original score and feature archives without importing historical run scripts."""

import io
import json
import zipfile

import numpy as np
import pandas as pd

from .candidates import MODELS
from .records import read
from .scoring import choose, displace, grouped, squared_terms
from .statistics import SEED, require

TAGS = {name: tag for tag, name in MODELS.items()}


def read_scene(archive, key, cube, groups):
    record = json.loads(archive.read(key.rsplit("/", 1)[0] + "/result.json"))
    tag = TAGS[key.split("/")[1]]
    scene = record["scene"]
    require(record["completed"], f"Unfinished scene {scene}")
    with np.load(io.BytesIO(archive.read(key)), allow_pickle=False) as arrays:
        costs = np.stack([arrays[mode if cube else mode + "_cost"] for mode in "PTE"])
        if cube:
            labels = arrays["success"].astype(bool)
            require(
                len(record["candidates"]) == 62
                and record["candidates"][-2:] == ["cem_final", "zero"],
                "Unexpected Cube candidate order",
            )
            group = record["original_episode"]
        else:
            labels = np.array([trial[-1]["success"] for trial in record["physical"]], bool)
            group = groups[scene] if tag.startswith("P") else scene
    require(
        costs.shape == (3, 62, 5) and labels.shape == (62,) and np.isfinite(costs).all(),
        f"Invalid {tag} arrays for scene {scene}",
    )
    np.testing.assert_array_equal(costs[:, :, -1].argmin(1), [record["selected"][m] for m in "PTE"])
    identity = (record["row"], record.get("action_sha256"))
    return tag, (scene, group, labels, costs, identity)


def read_banks(evidence, cube, groups, shortlist):
    records = {tag: [] for tag in MODELS}
    motion = {}
    for path, is_cube in ((evidence, False), (cube, True)):
        suffix = "/scores.npz" if is_cube else "/endpoint_features.npz"
        with zipfile.ZipFile(path) as archive:
            for key in archive.namelist():
                if not key.endswith(suffix):
                    continue
                tag, row = read_scene(archive, key, is_cube, groups)
                records[tag].append(row)
                if tag == "PL":
                    raw = archive.read(key.removesuffix(suffix) + "/actions.npy")
                    actions = np.load(io.BytesIO(raw), allow_pickle=False)
                    require(actions.shape == (62, 25, 2), "Invalid PushT actions")
                    motion[row[0]] = displace(actions)
    require(sorted(motion) == list(range(300)), "Missing PushT start")
    reference = (
        pd.read_csv(shortlist).query("k==62").set_index(["model", "scene"], verify_integrity=True)
    )
    banks = {}
    for tag, rows in records.items():
        rows.sort(key=lambda item: item[0])
        scenes, sources, labels, costs, _ = zip(*rows)
        require(len(set(scenes)) == len(scenes), f"Duplicate {tag} scene")
        banks[tag + "_data"] = np.stack(costs)
        banks[tag + "_y"] = np.stack(labels)
        banks[tag + "_id"] = np.array(scenes)
        banks[tag + "_group"] = np.array(sources, dtype=int)
        for scene, _, mask, values, _ in rows:
            hits = mask[values[:, :, -1].argmin(1)]
            expected = reference.loc[(MODELS[tag], scene), ["p", "t", "e", "library"]]
            np.testing.assert_array_equal([*hits, mask.any()], expected.to_numpy(int))
    for a, b in (("PL", "PC"), ("CL", "CJ")):
        for key in ("_id", "_group", "_y"):
            np.testing.assert_array_equal(banks[a + key], banks[b + key])
        require(
            [row[-1] for row in records[a]] == [row[-1] for row in records[b]],
            "Candidate records differ",
        )
    return banks, np.stack([motion[i] for i in range(300)])


def check_controls(terms, parts, native, weights, permutations, rows, labels):
    """Use the saved fitted weights. Each permutation is shared across all scenes."""
    picks = [
        choose(grouped(terms, order) @ w, native)
        for order, w in zip(permutations, weights[1:-1], strict=True)
    ]
    shuffled = choose(parts @ weights[-1], native)
    for criterion, truth in labels.items():
        row = rows.loc[criterion]
        hits = np.asarray(truth)[picks]
        expected = row[[f"random_{i:02d}" for i in range(len(picks))]]
        np.testing.assert_array_equal(hits, expected.to_numpy(int))
        np.testing.assert_allclose(hits.mean(), row.random_mean)
        require(truth[shuffled] == row.shuffled, "Shuffled control mismatch")


def read_components(path, axes_file, protocol, weights, decisions):
    axes = np.load(axes_file, allow_pickle=False)
    np.testing.assert_allclose(axes.T @ axes, np.eye(128), atol=1e-10)
    scenes = read(protocol)["scenes"]
    require(len(scenes) == 105, "Wrong held-out protocol")
    rng = np.random.default_rng(SEED)
    permutations = [rng.permutation(640) for _ in range(20)]
    decisions = decisions.set_index(
        ["scene", "mode", "criterion"], verify_integrity=True
    ).sort_index()
    arrays = {key: [] for key in ("P", "P_native", "E", "E_native", "official", "block")}
    with zipfile.ZipFile(path) as archive:
        for i, scene in enumerate(scenes):
            meta = json.loads(archive.read(f"{i:03d}/result.json"))
            require(
                meta["completed"]
                and meta["scene"] == scene["scene"] == i
                and meta["row"] == scene["row"],
                f"C-JEPA row mismatch at scene {i}",
            )
            endpoints = [states[-1] for states in meta["physical"]]
            arrays["official"].append([s["success"] for s in endpoints])
            arrays["block"].append(
                [s["block_position"] < 20 and s["block_angle"] < np.pi / 9 for s in endpoints]
            )
            with np.load(
                io.BytesIO(archive.read(f"{i:03d}/features.npz")), allow_pickle=False
            ) as values:
                for mode in ("P", "E"):
                    terms = squared_terms(
                        values[mode].astype(float), values["goal"].astype(float), axes
                    )
                    parts = grouped(terms)
                    native = values[mode + "_cost"][:, -1].astype(float)
                    labels = {name: arrays[name][-1] for name in ("official", "block")}
                    check_controls(
                        terms,
                        parts,
                        native,
                        weights,
                        permutations,
                        decisions.loc[(i, mode)],
                        labels,
                    )
                    np.testing.assert_allclose(native, parts.sum(1), rtol=2e-5, atol=2e-5)
                    require(
                        native.argmin() == parts.sum(1).argmin() == meta["selected"][mode],
                        f"C-JEPA winner changed for {mode} at {i}",
                    )
                    arrays[mode].append(parts)
                    arrays[mode + "_native"].append(native)
    for field in ("official", "block"):
        arrays[field] = np.asarray(arrays[field], dtype=np.int8)
    return {key: np.stack(rows) for key, rows in arrays.items()}
