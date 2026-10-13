"""Scene-paired horizon-error analysis; candidates are not independent samples."""
import argparse,json
from pathlib import Path
import numpy as np


def analyze(runs,scene_ids):
    rows={}
    for root in runs:
        for f in root.glob('scene-*/scores.npz'):
            sid=int(f.parent.name.split('-')[1]);assert sid not in rows
            with np.load(f,allow_pickle=False) as z:
                p,t=z['P_mse'],z['T_mse']
                assert p.shape==t.shape==(62,5) and np.isfinite(p).all() and np.isfinite(t).all()
                np.testing.assert_array_equal(p[:,0],t[:,0])
                rows[sid]=dict(P=p.mean(0).tolist(),T=t.mean(0).tolist(),
                    fraction_candidates_P25_gt_P5=float((p[:,-1]>p[:,0]).mean()))
    assert set(rows)==set(scene_ids)
    ordered=[rows[s] for s in sorted(rows)]
    p=np.array([x['P'] for x in ordered]);t=np.array([x['T'] for x in ordered])
    rng=np.random.default_rng(20261010);ix=rng.integers(0,len(rows),(10000,len(rows)))
    def paired(v):return dict(mean=float(v.mean()),ci95=np.quantile(v[ix].mean(1),[.025,.975]).tolist())
    return dict(completed=True,scenes=len(rows),steps=[5,10,15,20,25],P_mean_curve=p.mean(0).tolist(),T_mean_curve=t.mean(0).tolist(),
        P25_minus_P5=paired(p[:,-1]-p[:,0]),T25_minus_T5=paired(t[:,-1]-t[:,0]),
        P25_minus_T25=paired(p[:,-1]-t[:,-1]),fraction_scenes_P25_gt_P5=float((p[:,-1]>p[:,0]).mean()),
        fraction_scenes_P_monotone_increasing=float((np.diff(p,axis=1)>=0).all(1).mean()),rows=rows,
        interpretation='Within-model latent MSE averaged over fixed62 candidates, scene-paired intervals. Horizon growth is not by itself proof of accumulated dynamics error: increasing target distance and initial interface mismatch remain possible contributors. T uses privileged real history. No cross-model MSE comparison.')


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--runs',nargs='+',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=analyze(a.runs,json.loads(a.selection.read_text())['all_scene_ids'])
    with a.output.open('x') as f:json.dump(result,f,indent=2)


if __name__=='__main__':main()
