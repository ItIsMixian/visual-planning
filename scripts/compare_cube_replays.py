"""Report old/v2 physical differences; never filter or alter the v2 bank."""
import argparse,json
from pathlib import Path
import numpy as np
from replay_cube_v2 import completed_stage,sha


def shared_state_delta(actual,before):
    """Compare saved common fields and expose unavailable legacy observations."""
    missing=sorted(set(actual)-set(before))
    delta={key:(np.asarray(value).reshape(-1)-np.asarray(before[key]).reshape(-1)).tolist()
           for key,value in actual.items() if key in before}
    return delta,missing


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ('old-bank','v2-bank','selection','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    ids=json.loads(a.selection.read_text())['all_scene_ids']
    changed_scenes=[];coverage_changes=[];changed_candidates=0;total=0;max_dist=0.
    steps=[5,10,15,20,25]
    unavailable=set()
    for sid in ids:
        scene=a.old_bank/f'scene-{sid:03d}'
        capture,replay=completed_stage(scene,'capture'),completed_stage(scene,'replay')
        names=json.loads((capture/'config.json').read_text())['candidates'][:62]
        oldrows=json.loads((replay/'measurements.json').read_text())
        old={(r['candidate'],r['step']):r for r in oldrows}
        traces=json.loads((replay/'physical_states.json').read_text())
        physical={(r['candidate'],r['step']):r for batch in traces for r in batch}
        hit=list(a.v2_bank.glob(f'worker-*/scene-{sid:03d}'));assert len(hit)==1
        meta=json.loads((hit[0]/'result.json').read_text());assert meta['completed']
        old_actions=np.load(capture/'candidate_actions.npy',allow_pickle=False)[0,:62]
        assert sorted(x['index'] for x in meta['candidates'])==list(range(62))
        rows=[];old_coverage=False;new_coverage=False
        for k,name in enumerate(names):
            with np.load(hit[0]/f'candidate-{k:03d}.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['actions'],old_actions[k])
                new_success=bool(z['success'][-1]);old_success=bool(old[name,25]['endpoint_success'])
                old_coverage|=old_success;new_coverage|=new_success
                ds=float(z['distance_m'][-1])-old[name,25]['actual_distance_m']
                max_dist=max(max_dist,abs(ds));total+=1
                changed_candidates+=int(new_success!=old_success)
                comparisons=[]
                for step in steps:
                    before=physical[name,step]
                    # The old bank did not retain full qpos/qvel. Report only
                    # genuinely shared observations, never synthesize old state.
                    prop=z['proprio'][step-1]
                    actual={'cube_pos':z['cube_pos'][step-1], 'effector_pos':prop[:3],
                            'effector_yaw':prop[3:4], 'gripper_joint_normalized':prop[5:6]}
                    delta,missing=shared_state_delta(actual,before);unavailable.update(missing)
                    comparisons.append(dict(step=step,distance_delta_m=float(z['distance_m'][step-1])-old[name,step]['actual_distance_m'],
                        state_delta=delta,unavailable_old_fields=missing))
                rows.append(dict(index=k,candidate=name,old_success=old_success,v2_success=new_success,
                    label_changed=old_success!=new_success,terminal_distance_delta_m=ds,steps=comparisons))
        if any(x['label_changed'] for x in rows):changed_scenes.append(sid)
        if old_coverage!=new_coverage:coverage_changes.append(dict(scene=sid,old=old_coverage,v2=new_coverage))
        (a.output/f'scene-{sid:03d}.json').write_text(json.dumps(dict(scene=sid,candidates=rows),indent=2))
    result=dict(completed=True,scenes=len(ids),candidates=total,label_changed_candidates=changed_candidates,
        label_changed_scenes=changed_scenes,coverage_changes=coverage_changes,max_abs_terminal_distance_delta_m=max_dist,
        unavailable_old_fields=['qpos','qvel','ctrl','qacc','qacc_warmstart','full_proprio']+sorted(unavailable),
        purpose='Descriptive comparison only; no acceptance selection or protocol tuning')
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
