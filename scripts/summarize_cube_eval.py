"""Validate and summarize a completed Cube pilot without rerunning evaluation."""
import argparse
import csv
import json
import math
from pathlib import Path


def summarize(run):
    def read(name):
        return json.loads((run / name).read_text(encoding='utf-8'))
    result, config, scenes = read('result.json'), read('eval_config.json'), read('scenes.json')
    actions, trace, initial = read('actions.json'), read('success_trace.json'), read('initial_goal_audit.json')
    n = config['num_eval']
    assert result['completed'] and len(scenes) == n
    assert len(actions) == len(trace) == config['eval_budget'] == result['action_steps']
    assert len(initial) == n and len({s['row'] for s in scenes}) == n
    for step in actions:
        assert len(step) == n
        assert all(len(a) == 5 and all(math.isfinite(v) for v in a) for a in step)
    assert all(len(step) == n for step in trace)
    for i, scene in enumerate(scenes):
        assert scene['scene'] == initial[i]['scene'] == i
        assert scene['row'] == initial[i]['row']
        assert scene['success'] == any(step[i] for step in trace) == bool(result['episode_successes'][i])
        assert scene['first_success_step'] == next((j+1 for j, step in enumerate(trace) if step[i]), None)
        assert (run / scene['video']).is_file()
    k = sum(s['success'] for s in scenes)
    assert math.isclose(result['success_rate'], 100*k/n, abs_tol=1e-9)
    p, z = k/n, 1.959963984540054
    center = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    groups = {}
    for within in [True, False]:
        indices = [i for i,v in enumerate(initial) if v['initially_within_4cm'] == within]
        successes = sum(scenes[i]['success'] for i in indices)
        groups['initially_within_4cm' if within else 'initially_beyond_4cm'] = dict(n=len(indices), successes=successes,
            rate=successes/len(indices) if indices else None)
    summary = dict(validated=True, n=n, successes=k, rate=p, wilson95=[center-radius,center+radius], groups=groups,
                   elapsed_seconds=result['elapsed_seconds'], action_audit=read('action_audit.json'),
                   interval_note='Descriptive binomial Wilson interval; one checkpoint, one selection seed, no seed-variance estimate')
    (run/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    rows = [dict(**scene, initial_goal_distance_m=initial[i]['initial_goal_distance_m'],
                 initially_within_4cm=initial[i]['initially_within_4cm']) for i,scene in enumerate(scenes)]
    with (run/'scenes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return summary



def compare(reference, run):
    def read(folder, name):
        return json.loads((folder/name).read_text(encoding='utf-8'))
    before, after = read(reference, 'scenes.json'), read(run, 'scenes.json')
    assert len(before) == len(after) == 30
    for a,b in zip(before,after):
        for key in ['scene','row','episode','start_step','goal_step','reset_seed']:
            assert a[key] == b[key], f'Pairing mismatch: {key}'
    cfg_a,cfg_b = read(reference,'eval_config.json'), read(run,'eval_config.json')
    for k in cfg_a:
        if k != 'action_bounds':
            assert cfg_a[k] == cfg_b[k], f'Config mismatch: {k}'
    for name in ['model_config.json','scaler.json','sources.json']:
        assert read(reference,name) == read(run,name), f'Provenance mismatch: {name}'
    assert read(run,'boundary_tests.json')['passed']
    assert read(run,'action_audit.json')['outside_box_components'] == 0
    projection=read(run,'projection_audit.json')
    assert projection['calls'] == 30*30*2
    initial=read(run,'initial_goal_audit.json')
    transitions=[]
    for a,b in zip(before,after):
        transitions.append(dict(scene=a['scene'],row=a['row'],before=a['success'],after=b['success'],
                                initially_within_4cm=initial[a['scene']]['initially_within_4cm']))
    groups={}
    for label,rows in [('all',transitions),('initially_beyond_4cm',[r for r in transitions if not r['initially_within_4cm']])]:
        groups[label]={'n':len(rows),'before_successes':sum(r['before'] for r in rows),'after_successes':sum(r['after'] for r in rows),
                       'gained':[r['scene'] for r in rows if not r['before'] and r['after']],
                       'lost':[r['scene'] for r in rows if r['before'] and not r['after']]}
    value=dict(reference=reference.name,run=run.name,matched_protocol_except_action_bounds=True,groups=groups,projection=projection)
    (run/'paired_comparison.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    with (run/'paired_scenes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(transitions[0])); w.writeheader(); w.writerows(transitions)
    return value


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--reference-run',type=Path)
    args=parser.parse_args()
    print(json.dumps(summarize(args.run),indent=2))

    if args.reference_run:
        print(json.dumps(compare(args.reference_run,args.run),indent=2))
