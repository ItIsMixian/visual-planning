"""DINO-WM P/T/E on a downloaded diagnostic release cohort, CPU only.

Scores the 62 stored candidates of every scene; never resamples candidates or
re-simulates. Uses the saved frames at steps 5, 10, 15, 20 and 25.
"""

import argparse
import json
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
from dinowm_model_adapter import DinoWMAdapter, file_sha


def load_scene(cohort, record, kind, pusht_proprio=False):
    sid = record["scene"]
    files = record["files"]

    def checked(rel):
        p = cohort / rel
        assert file_sha(p) == files[rel]["sha256"], ("Release file hash mismatch", p)
        return p

    prefix = f"scenes/{sid:06d}/"
    with np.load(checked(prefix + "source_window.npz"), allow_pickle=False) as z:
        initial, goal = z["pixels"][0].copy(), z["pixels"][25].copy()
    actions = np.load(checked(prefix + "actions.npy"), allow_pickle=False)
    if kind == "cube_v2":
        meta = json.loads(checked(prefix + "replay/result.json").read_text())
        terminal = {x["index"]: x["terminal_success"] for x in meta["candidates"]}
        assert sorted(terminal) == list(range(62))
        frames, success = [], []
        for k in range(62):
            with np.load(checked(prefix + f"replay/candidate-{k:03d}.npz"), allow_pickle=False) as z:
                assert np.array_equal(z["actions"], actions[k]) and z["pixels"].shape[0] == 25
                frames.append(z["pixels"][[4, 9, 14, 19, 24]])
                success.append(bool(z["success"][-1]))
                assert success[-1] == terminal[k]
        frames = np.stack(frames)
    else:
        with np.load(checked(prefix + "replay_pixels.npz"), allow_pickle=False) as z:
            frames = z["pixels"].copy()
        physical = json.loads(checked(prefix + "result.json").read_text())["physical"]
        success = [x[-1]["success"] for x in physical]
    out = dict(
        initial=initial,
        goal=goal,
        actions=actions,
        frames=frames,
        success=np.asarray(success, bool),
        action_sha256=files[prefix + "actions.npy"]["sha256"],
    )
    if pusht_proprio:
        # PushT proprio = agent position + velocity = state[[0,1,5,6]]; used only by the official weights.
        with np.load(checked(prefix + "source_window.npz"), allow_pickle=False) as z:
            window = z["proprio"][[0, 25]].copy()
        with np.load(checked(prefix + "features.npz"), allow_pickle=False) as z:
            future = z["states"][:, [4, 9, 14, 19, 24]][..., [0, 1, 5, 6]].astype(np.float32)
        out.update(initial_proprio=window[0], goal_proprio=window[1], future_proprio=future)
    assert actions.shape[:2] == (62, 25) and frames.shape[:2] == (62, 5) and out["success"].shape == (62,)
    assert np.isfinite(actions).all() and np.abs(actions).max() <= 1.000001
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["source", "run-dir", "torch-hub-dir", "cohort", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--kind", choices=["cube_v2", "planar"], required=True)
    p.add_argument("--checkpoint", default="model_latest.pth")
    p.add_argument(
        "--weights",
        choices=["fafraob", "official"],
        default="fafraob",
        help="official = facebook/jepa-wms dino_wm_pusht (PushT only)",
    )
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=62)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    try:
        run(a)
    except Exception:
        (a.output / "failure.txt").write_text(traceback.format_exc())
        raise


def run(a):
    import importlib.metadata

    manifest = json.loads((a.cohort / "manifest.json").read_text())
    records = sorted(manifest["scenes"], key=lambda r: r["scene"])[a.shard :: a.shards]
    if a.limit:
        records = records[: a.limit]
    if a.weights == "official":
        assert a.kind == "planar"
        from dinowm_official_adapter import OfficialDinoWMAdapter

        model = OfficialDinoWMAdapter(a.source, a.run_dir, a.torch_hub_dir, a.checkpoint, a.output, threads=a.threads)
    else:
        model = DinoWMAdapter(a.source, a.run_dir, a.torch_hub_dir, a.checkpoint, threads=a.threads)
    here = Path(__file__).resolve().parent

    def git(*c, cwd=here):
        return subprocess.run(["git", *c], cwd=cwd, capture_output=True, text=True).stdout.strip()

    identity = dict(
        cohort=manifest["name"],
        kind=a.kind,
        manifest_sha256=file_sha(a.cohort / "manifest.json"),
        protocol_sha256=file_sha(a.cohort / "protocol.json"),
        checkpoint=model.provenance,
        run_dir=str(a.run_dir),
        scenes=[r["scene"] for r in records],
        shard=a.shard,
        shards=a.shards,
        batch=a.batch,
        threads=a.threads,
        weights=a.weights,
        code=dict(
            research=git("rev-parse", "HEAD"),
            research_dirty=bool(git("status", "--porcelain")),
            source=git("rev-parse", "HEAD", cwd=a.source),
            source_dirty=bool(git("status", "--porcelain", cwd=a.source)),
            torch_hub_dinov2=git("rev-parse", "HEAD", cwd=a.torch_hub_dir / "facebookresearch_dinov2_main"),
        ),
        script_sha256=file_sha(Path(__file__)),
        adapter_sha256=file_sha(
            here / ("dinowm_official_adapter.py" if a.weights == "official" else "dinowm_model_adapter.py")
        ),
        versions={
            k: importlib.metadata.version(k)
            for k in ["torch", "torchvision", "numpy", "hydra-core"]
            + (["tensordict", "timm"] if a.weights == "official" else [])
        },
        scores=["P", "T", "E"],
        score_steps=[5, 10, 15, 20, 25],
        selection="argmin of step-25 cost; tie_success = mean success over exact minimum ties",
        scope="Frozen candidate diagnostic, no CEM changes or model training",
    )
    (a.output / "protocol_identity.json").write_text(json.dumps(identity, indent=2))
    for record in records:
        started = time.monotonic()
        sid = record["scene"]
        dest = a.output / f"scene-{sid:06d}"
        dest.mkdir()
        s = load_scene(a.cohort, record, a.kind, pusht_proprio=a.weights == "official")
        success = s["success"]
        scores = {k: [] for k in "PTE"}
        errors = {k: [] for k in ["P", "T", "static"]}
        witnesses = []
        for lo in range(0, 62, a.batch):
            hi = min(62, lo + a.batch)
            if a.weights == "official":
                ss, ee, ww = model.score(
                    s["initial"],
                    s["initial_proprio"],
                    s["goal"],
                    s["goal_proprio"],
                    s["frames"][lo:hi],
                    s["future_proprio"][lo:hi],
                    s["actions"][lo:hi],
                    native_check=lo == 0,
                )
            else:
                ss, ee, ww = model.score(
                    s["initial"], s["goal"], s["frames"][lo:hi], s["actions"][lo:hi], native_check=lo == 0
                )
            for k in scores:
                scores[k].append(ss[k])
            for k in errors:
                errors[k].append(ee[k])
            witnesses.append((lo, ss, ww))
        scores = {k: np.concatenate(v) for k, v in scores.items()}
        errors = {k: np.concatenate(v) for k, v in errors.items()}
        selected = {k: int(v[:, -1].argmin()) for k, v in scores.items()}
        tie = {k: float(success[v[:, -1] == v[:, -1].min()].mean()) for k, v in scores.items()}
        out = {x: v for x, v in witnesses[0][2].items() if x.startswith("goal")}
        for k, index in selected.items():
            lo, ss, w = next(x for x in witnesses if x[0] <= index < x[0] + len(x[1][k]))
            assert lo + w[k + "_index"] == index
            out.update({x: v for x, v in w.items() if x.split("_")[0] == k and x != k + "_index"})
            np.testing.assert_allclose(model.witness_cost(w, k), scores[k][index, -1], rtol=1e-5, atol=1e-7)
        np.savez_compressed(
            dest / "scores.npz", **scores, **{k + "_mse": v for k, v in errors.items()}, success=success
        )
        np.savez_compressed(dest / "selected_features.npz", **out)
        result = dict(
            completed=True,
            scene=sid,
            original_row=record["original_row"],
            coverage=bool(success.any()),
            selected=selected,
            selected_success={k: bool(success[i]) for k, i in selected.items()},
            tie_success=tie,
            action_sha256=s["action_sha256"],
            first_step_P_T_equal=True,
            native_P_cost_check=True,
            seconds=time.monotonic() - started,
        )
        (dest / "result.json").write_text(json.dumps(result, indent=2))
        print("COMPLETE", manifest["name"], sid, result["selected_success"], round(result["seconds"], 1), flush=True)
    (a.output / "result.json").write_text(json.dumps(dict(completed=True, scenes=len(records))))


if __name__ == "__main__":
    main()
