"""Summarize DINO-WM release-cohort runs: four groups, P/T/E success, scene-paired
bootstrap, pairing with the stored LeWM selections (planar), error growth."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_statistics import cluster_bootstrap_weights
from dinowm_model_adapter import file_sha


def bootstrap(values, weights=None, seed=42, draws=10000):
    """weights: (draws, n) cluster-resampling weights; None = resample scenes."""
    v = np.asarray(values, float)
    means = (
        weights @ v
        if weights is not None
        else v[np.random.default_rng(seed).integers(0, len(v), (draws, len(v)))].mean(1)
    )
    return dict(mean=float(v.mean()), ci95=[float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--kind", choices=["cube_v2", "planar"], required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scenes", type=Path, required=True, help="JSONL deliverable, one line per scene")
    p.add_argument(
        "--cluster-key", help="source.json selection_record field to cluster-bootstrap on (PushT val: original demos)"
    )
    a = p.parse_args()
    assert not a.output.exists() and not a.scenes.exists()
    manifest = json.loads((a.cohort / "manifest.json").read_text())
    records = {r["scene"]: r for r in manifest["scenes"]}
    found = {}
    for run in a.runs:
        identity = json.loads((run / "protocol_identity.json").read_text())
        assert identity["manifest_sha256"] == file_sha(a.cohort / "manifest.json") and identity["kind"] == a.kind
        for q in run.glob("scene-*/result.json"):
            r = json.loads(q.read_text())
            assert r["completed"] and r["scene"] not in found
            found[r["scene"]] = (q.parent, r, identity)
    assert set(found) == set(records), ("Missing/extra scenes", len(found), len(records))
    rows = []
    lines = []
    errors = {k: [] for k in ["P", "T", "static"]}
    for sid, (folder, r, identity) in sorted(found.items()):
        prefix = f"scenes/{sid:06d}/"
        d = a.cohort / prefix
        assert r["action_sha256"] == records[sid]["files"][prefix + "actions.npy"]["sha256"]
        with np.load(folder / "scores.npz") as z:
            scores = {k: z[k].copy() for k in "PTE"}
            success = z["success"].copy()
            for k in errors:
                errors[k].append(z[k + "_mse"].mean(0))
        if a.kind == "cube_v2":
            with np.load(d / "replay/candidate-000.npz") as z:
                initial_success = bool(np.linalg.norm(z["initial_cube_pos"] - z["goal_pos"]) <= 0.04)
            lewm = None
        else:
            initial_success = False  # planar protocols already exclude native initial success
            lewm = json.loads((d / "result.json").read_text())["selected_success"]
        sel = {k: bool(success[int(v[:, -1].argmin())]) for k, v in scores.items()}
        assert sel == r["selected_success"]
        group = (
            "P_success"
            if sel["P"]
            else (
                "no_success_candidate"
                if not success.any()
                else ("P_fail_E_success" if sel["E"] else "both_fail_with_coverage")
            )
        )
        cluster = (
            json.loads((d / "source.json").read_text())["selection_record"][a.cluster_key] if a.cluster_key else sid
        )
        rows.append(
            dict(
                scene=sid,
                cluster=cluster,
                initial_success=initial_success,
                group=group,
                coverage=bool(success.any()),
                selected_success=sel,
                tie_success=r["tie_success"],
                lewm_selected_success=lewm,
            )
        )
        lines.append(
            dict(
                cohort=manifest["name"],
                scene=sid,
                original_row=r["original_row"],
                run=str(folder.parent),
                group=group,
                coverage=bool(success.any()),
                selected=r["selected"],
                selected_success=sel,
                tie_success=r["tie_success"],
                candidate_success=success.tolist(),
                scores={k: v.tolist() for k, v in scores.items()},
            )
        )

    def stats(rs):
        w = cluster_bootstrap_weights([x["cluster"] for x in rs], replicates=10000, seed=42) if a.cluster_key else None
        out = dict(
            n=len(rs),
            clusters=len({x["cluster"] for x in rs}),
            groups={
                g: sum(x["group"] == g for x in rs)
                for g in ["P_success", "no_success_candidate", "P_fail_E_success", "both_fail_with_coverage"]
            },
            coverage=float(np.mean([x["coverage"] for x in rs])),
            success={k: bootstrap([x["tie_success"][k] for x in rs], w) for k in "PTE"},
            paired={
                f"{b}-{c}": bootstrap([x["tie_success"][b] - x["tie_success"][c] for x in rs], w)
                for b, c in [("E", "P"), ("T", "P"), ("E", "T")]
            },
        )
        if rs and rs[0]["lewm_selected_success"] is not None:
            out["lewm_selected_success"] = {
                k: float(np.mean([x["lewm_selected_success"][k] for x in rs])) for k in "PTE"
            }
            out["dinowm_minus_lewm_selected"] = {
                k: bootstrap([x["selected_success"][k] - x["lewm_selected_success"][k] for x in rs], w) for k in "PTE"
            }
        return out

    summary = dict(
        cohort=manifest["name"],
        kind=a.kind,
        runs=[str(x) for x in a.runs],
        checkpoint=next(iter(found.values()))[2]["checkpoint"],
        all=stats(rows),
        excluding_initial_success=stats([x for x in rows if not x["initial_success"]]),
        initial_success_scenes=[x["scene"] for x in rows if x["initial_success"]],
        mean_feature_mse_by_step={k: np.mean(v, 0).tolist() for k, v in errors.items()},
        notes=[
            "success uses exact-minimum tie averaging; groups use the argmin candidate",
            f"bootstrap: 10000 {'cluster (' + a.cluster_key + ')' if a.cluster_key else 'scene'} resamples, seed 42, 95% percentile interval",
            "mean_feature_mse_by_step: candidate-averaged, steps 5..25; static = initial frame vs real frame",
        ],
        rows=rows,
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.scenes.parent.mkdir(parents=True, exist_ok=True)
    a.scenes.write_text("".join(json.dumps(x) + "\n" for x in lines))
    summary.update(
        scenes_file=str(a.scenes),
        scenes_sha256=file_sha(a.scenes),
        scores_layout="scores[P|T|E][candidate][k] = feature MSE to goal at step 5*(k+1); selection uses k=4",
        run_identities={str(x): json.loads((x / "protocol_identity.json").read_text()) for x in a.runs},
    )
    a.output.write_text(json.dumps(summary, indent=2))
    s = summary["excluding_initial_success"]
    print(manifest["name"], s["n"], s["groups"], {k: round(v["mean"], 3) for k, v in s["success"].items()})


if __name__ == "__main__":
    main()
