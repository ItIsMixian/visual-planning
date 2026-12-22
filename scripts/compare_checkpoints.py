"""Scene-paired differences between DINO-WM checkpoints evaluated on one cohort.

Reads the per-scene JSONL files written by summarize_dinowm_release.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from summarize_dinowm_release import bootstrap

GROUPS = ["P_success", "no_success_candidate", "P_fail_E_success", "both_fail_with_coverage"]


def metrics(row):
    return {
        **{k: row["tie_success"][k] for k in "PTE"},
        "P_fail_E_success": float(row["group"] == "P_fail_E_success"),
        "both_fail_with_coverage": float(row["group"] == "both_fail_with_coverage"),
    }


def compare(arms, pairs):
    """arms: {name: {scene: row}}; pairs: [(treatment, control)]."""
    scenes = sorted(next(iter(arms.values())))
    assert all(sorted(rows) == scenes for rows in arms.values()), "Scene sets must match"
    values = {name: [metrics(rows[s]) for s in scenes] for name, rows in arms.items()}
    keys = list(values[next(iter(arms))][0])
    result = dict(n=len(scenes), bootstrap="scene-paired, 10000 draws, seed 42", arms={}, pairs={})
    for name, rows in arms.items():
        result["arms"][name] = {k: float(np.mean([v[k] for v in values[name]])) for k in keys}
        result["arms"][name]["groups"] = {g: sum(r["group"] == g for r in rows.values()) for g in GROUPS}
        result["arms"][name]["covered_scenes_E_wrong"] = sum(
            r["coverage"] and not r["selected_success"]["E"] for r in rows.values()
        )
    for a, b in pairs:
        result["pairs"][f"{a} - {b}"] = {
            k: bootstrap([x[k] - y[k] for x, y in zip(values[a], values[b])]) for k in keys
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+", metavar="NAME=SCENES_JSONL")
    p.add_argument("--pairs", nargs="+", required=True, metavar="TREATMENT:CONTROL")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    arms = {}
    for arm in a.arms:
        name, path = arm.split("=", 1)
        arms[name] = {r["scene"]: r for r in map(json.loads, Path(path).read_text().splitlines())}
    result = compare(arms, [tuple(x.split(":")) for x in a.pairs])
    a.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
