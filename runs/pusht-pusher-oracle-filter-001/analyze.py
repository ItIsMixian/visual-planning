from pathlib import Path
import csv, hashlib, json, platform, subprocess, zipfile
import numpy as np

out = Path(__file__).resolve().parent
runs = out.parent
inputs = {
    "bank": runs/"four-cell-diagnostics-001/evidence.zip",
    "LeWM": runs/"pusht-temporal-distance-001/euclidean-scores.npz",
    "v3": runs/"pusht-temporal-distance-v3-002/qrl-scores.npz",
    "reference": runs/"pusht-temporal-distance-v3-002/head-results.json",
}
scores = {}
for method in ("LeWM", "v3"):
    with np.load(inputs[method]) as arrays:
        scores[method] = {mode: arrays[mode] for mode in "PTE"}
ref = json.loads(inputs["reference"].read_text())
records = []
with zipfile.ZipFile(inputs["bank"]) as archive:
    for name in archive.namelist():
        if "/lewm-pusht-diagnostic-002/" not in name or "/scene-" not in name or not name.endswith("/result.json"):
            continue
        record = json.loads(archive.read(name))
        scene = record["scene"]
        ends = [traj[-1] for traj in record["physical"]]
        push, block, angle, joint = (np.array([p[key] for p in ends]) for key in
                                    ("agent_position","block_position","block_angle","joint_position"))
        assert len(ends)==62 and np.isfinite([push,block,angle,joint]).all()
        np.testing.assert_allclose(np.hypot(push,block),joint)
        block_ok = (block<20) & (angle<np.pi/9)
        ok = (joint<20) & (angle<np.pi/9)
        assert np.array_equal(ok,[p["success"] for p in ends])
        keep = np.flatnonzero(push<20)
        for method, modes in scores.items():
            for mode, matrix in modes.items():
                cost = matrix[scene]
                assert cost.shape==(62,) and np.isfinite(cost).all()
                old = int(cost.argmin())
                if method=="LeWM":
                    assert old==record["selected"][mode]
                new = int(keep[cost[keep].argmin()]) if len(keep) else old
                records.append(dict(scene=scene,method=method,mode=mode,old=old,new=new,
                                    old_ok=bool(ok[old]),new_ok=bool(ok[new]),bank_ok=bool(ok.any()),
                                    block_ok=bool(block_ok[old]),new_block_ok=bool(block_ok[new]),
                                    push=float(push[old]),new_push=float(push[new]),
                                    remaining=len(keep)))
assert len(records)==1800 and len({(r["scene"],r["method"],r["mode"]) for r in records})==1800
records.sort(key=lambda r:(r["method"],r["mode"],r["scene"]))
with (out/"scenes.csv").open("x", newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
summary={}
for method, key in [("LeWM","euclidean"),("v3","qrl")]:
    for mode in "PTE":
        rows=[r for r in records if r["method"]==method and r["mode"]==mode]
        def count(predicate):
            return sum(bool(predicate(r)) for r in rows)
        pusher_cases=[r for r in rows if r["block_ok"] and not r["old_ok"]]
        stats=dict(original=count(lambda r:r["old_ok"]), filtered=count(lambda r:r["new_ok"]),
                   rescue=count(lambda r:r["new_ok"] and not r["old_ok"]),
                   harm=count(lambda r:r["old_ok"] and not r["new_ok"]),
                   recoverable=count(lambda r:r["bank_ok"] and not r["old_ok"]),
                   pusher_cases=len(pusher_cases),pusher_cases_recoverable=sum(r["bank_ok"] for r in pusher_cases),
                   pusher_cases_rescued=sum(r["new_ok"] for r in pusher_cases),
                   pusher_alone_fails=sum(r["push"]>=20 for r in pusher_cases),
                   all_filtered=count(lambda r:r["remaining"]==0),
                   block_after=count(lambda r:r["new_block_ok"]))
        assert stats["original"]==ref["methods"][key][mode]["official"]["success"]
        assert count(lambda r:r["block_ok"])==ref["methods"][key][mode]["block"]["success"]
        assert stats["harm"]==0 and count(lambda r:r["bank_ok"])==288
        summary[f"{method}-{mode}"]=stats
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):
            h.update(chunk)
    return h.hexdigest()
result=dict(summary=summary,status="success",device="CPU",python=platform.python_version(),numpy=np.__version__,
            git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            dirty=bool(subprocess.check_output(["git","status","--porcelain"])),
            hashes={str(path.relative_to(runs)):sha(path) for path in [*inputs.values(),Path(__file__),out/'protocol.txt']})
(out/"result.json").write_text(json.dumps(result,indent=2))
print(json.dumps(summary,indent=1))

