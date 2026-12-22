"""Ranking quality and relative rollout error of DINO-WM checkpoints on one cohort.

Reads the scores.npz files written by diagnose_dinowm_release.py.
AUROC: probability that a successful candidate has lower cost than a failed one.
Relative error: feature MSE of the prediction / feature MSE of the initial frame,
both against the real frame, so the encoder's feature scale cancels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def auroc(cost, success):
    ranks = rankdata(-cost)
    n1 = success.sum()
    n0 = len(success) - n1
    return (ranks[success].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load(run):
    out = {}
    for path in sorted(run.glob("shard-*/scene-*/scores.npz")):
        with np.load(path) as z:
            out[int(path.parent.name.split("-")[1])] = {k: z[k] for k in z.files}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+", metavar="NAME=RUN_DIR", help="run directory that holds shard-*/")
    p.add_argument("--pairs", nargs="+", required=True, metavar="TREATMENT:CONTROL")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    data = {name: load(Path(path)) for name, path in (x.split("=", 1) for x in a.arms)}
    first = next(iter(data.values()))
    scenes = sorted(first)
    assert scenes and all(sorted(d) == scenes for d in data.values()), "Scene sets must match"
    assert all((d[s]["success"] == first[s]["success"]).all() for d in data.values() for s in scenes)
    mixed = [s for s in scenes if 0 < first[s]["success"].sum() < len(first[s]["success"])]

    values = {}
    for name, d in data.items():
        values[name] = {f"auroc_{k}": np.array([auroc(d[s][k][:, -1], d[s]["success"]) for s in mixed]) for k in "PTE"}
        for k in "PT":
            values[name][f"relative_error_{k}"] = np.array(
                [(d[s][f"{k}_mse"] / d[s]["static_mse"]).mean(0) for s in scenes]
            )

    rng = np.random.default_rng(42)

    def interval(x):
        means = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        return dict(mean=float(x.mean()), ci95=[float(q) for q in np.percentile(means, [2.5, 97.5])])

    result = dict(
        n_scenes=len(scenes),
        n_scenes_with_success_and_failure=len(mixed),
        bootstrap="scene-paired, 10000 draws, seed 42; relative_error differences use step 25",
        arms={name: {k: v.mean(0).tolist() for k, v in m.items()} for name, m in values.items()},
        pairs={},
    )
    for x, y in (pair.split(":") for pair in a.pairs):
        result["pairs"][f"{x} - {y}"] = {
            k: interval(values[x][k] - values[y][k] if k.startswith("auroc") else (values[x][k] - values[y][k])[:, -1])
            for k in values[x]
        }
    a.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
