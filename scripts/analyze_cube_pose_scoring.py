"""Exploratory conditional associations between realized score and arm pose.

This does not causally decompose the latent cost into physical components.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def association(y,x,controls):
    design=np.column_stack([np.ones(len(y)),controls])
    ry=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
    rx=x-design@np.linalg.lstsq(design,x,rcond=None)[0]
    if np.std(rx)<1e-10 or np.std(ry)<1e-10:return None
    return float(np.corrcoef(rx,ry)[0,1])


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ['summary','prepared','run','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import h5py,hdf5plugin
    main=json.loads(a.summary.read_text());assert main['complete']
    selected=json.loads((a.prepared/'selection.json').read_text());scenes={s['scene']:s for s in selected['scenes']}
    records=[]
    with h5py.File(a.prepared/'fresh.h5') as f:
        for result in main['records']:
            i=result['scene'];folder=a.run/f'scene-{i:03d}'
            complete=[x for x in folder.glob('replay-*') if (x/'result.json').exists() and json.loads((x/'result.json').read_text()).get('completed')]
            assert len(complete)==1;replay=complete[0]
            rows=[r for r in json.loads((replay/'measurements.json').read_text()) if r['step']==25]
            states={r['candidate']:r for group in json.loads((replay/'physical_states.json').read_text()) for r in group if r['step']==25}
            goalrow=scenes[i]['goal_row'];cube=np.asarray(f['privileged_block_0_pos'][goalrow]);arm=np.asarray(f['proprio_effector_pos'][goalrow]);grip=np.asarray(f['proprio_gripper_opening'][goalrow]);yaw=np.asarray(f['proprio_effector_yaw'][goalrow])
            table=[]
            for r in rows:
                s=states[r['candidate']];ey=s.get('effector_yaw');dy=None if ey is None else float(np.linalg.norm(np.arctan2(np.sin(np.asarray(ey)-yaw),np.cos(np.asarray(ey)-yaw))))
                table.append(dict(candidate=r['candidate'],latent_cost=r['actual_goal_cost'],cube_distance_m=r['actual_distance_m'],
                    cube_error_xyz=(np.asarray(s['cube_pos'])-cube).tolist(),arm_distance_m=float(np.linalg.norm(np.asarray(s['effector_pos'])-arm)),
                    gripper_error=float(np.linalg.norm(np.asarray(s['gripper_joint_normalized'])-grip)),yaw_error_rad=dy))
            y=np.array([r['latent_cost'] for r in table]);d=np.array([r['cube_distance_m'] for r in table]);xyz=np.array([r['cube_error_xyz'] for r in table]);controls=np.column_stack([xyz,d,d*d])
            correlations={key:association(y,np.array([r[key] for r in table]),controls) for key in ['arm_distance_m','gripper_error']}
            if all(r['yaw_error_rad'] is not None for r in table):correlations['yaw_error_rad']=association(y,np.array([r['yaw_error_rad'] for r in table]),controls)
            winners=np.flatnonzero(y==y.min());successful=np.flatnonzero(d<=.04);pairs=[]
            if len(successful) and np.any(d[winners]>.04):
                for bad in winners[d[winners]>.04]:
                    for good in successful:
                        pairs.append({'chosen_failure':table[int(bad)],'successful_alternative':table[int(good)],
                            'cube_distance_gap_m':float(d[bad]-d[good]),'within_5mm_cube_error':bool(abs(d[bad]-d[good])<=.005),
                            'failed_has_closer_arm':bool(table[bad]['arm_distance_m']<table[good]['arm_distance_m']),
                            'failed_has_closer_gripper':bool(table[bad]['gripper_error']<table[good]['gripper_error'])})
            records.append(dict(scene=i,coverage=result['coverage'],e_success=result['scores']['E']['success'],conditional_correlations=correlations,failure_pairs=pairs))
    residual=[r for r in records if r['coverage'] and r['e_success']<1]
    out={'complete':True,'scope':'Exploratory associations only; regress out signed cube XYZ error, norm and squared norm. No causal decomposition; no metric fitted for evaluation.',
         'eligible_residual_scenes':len(residual),'residual_scenes':[r['scene'] for r in residual],
         'residual_with_failure_closer_arm':sum(any(p['failed_has_closer_arm'] for p in r['failure_pairs']) for r in residual),
         'residual_with_5mm_matched_pairs':sum(any(p['within_5mm_cube_error'] for p in r['failure_pairs']) for r in residual),
         'records':records}
    (a.output/'analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='records'},indent=2))


if __name__=='__main__':main()
