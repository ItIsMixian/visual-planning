"""Aggregate oracle-history diagnostics with episode-paired uncertainty."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from analyze_cube_selection_mechanism import HORIZONS, paired_ci, selection
from visual_planning.candidate_diagnostics import compare_candidate_costs


def review_case(rows, states):
    """Inspect oracle-history residuals without attributing them to architecture."""
    rr=sorted([r for r in rows if r['step']==25 and r['candidate']!='expert'],key=lambda r:r['candidate'])
    assert len({r['candidate'] for r in rr})==len(rr)
    distance=np.array([r['actual_distance_m'] for r in rr])
    chosen={}
    for label,key in [('free','predicted_goal_cost'),('teacher','teacher_goal_cost'),('realized','actual_goal_cost')]:
        sel=selection(np.array([r[key] for r in rr]),distance)
        chosen[label]=dict(sel,candidates=[rr[i]['candidate'] for i in sel['indices']])
    names=sorted({n for c in chosen.values() for n in c['candidates']} | {'zero'})
    details={}
    flat=[r for group in states for r in group]
    for name in names:
        endpoint=next(r for r in rr if r['candidate']==name)
        trace=sorted([r for r in flat if r['candidate']==name],key=lambda r:r['step'])
        assert [r['step'] for r in trace]==list(range(1,26))
        positions=np.array([r['cube_pos'] for r in trace])
        ds=np.array([r['distance_m'] for r in trace])
        np.testing.assert_allclose(ds[-1],endpoint['actual_distance_m'],rtol=0,atol=1e-10)
        e=endpoint['actual_goal_cost'];t=endpoint['teacher_goal_cost'];err=endpoint['teacher_prediction_error']
        # ||pred-goal||² - ||real-goal||² = ||pred-real||² + 2 <pred-real,real-goal>.
        cross=t-e-err
        details[name]=dict(endpoint=endpoint,
            teacher_score_bias=t-e,teacher_goal_cross_term=cross,
            real_goal_error_alignment_cosine=float(cross/(2*np.sqrt(err*e))) if err*e>0 else None,
            final_block_displacement_m=float(np.linalg.norm(positions[24]-positions[19])),
            displacement_step1_to25_m=float(np.linalg.norm(positions[-1]-positions[0])),
            min_distance_m=float(ds.min()),first_success_step=next((i+1 for i,d in enumerate(ds) if d<=.04),None),
            success_then_left=bool((ds<=.04).any() and ds[-1]>.04),
            checkpoints=[r for r in rows if r['candidate']==name],
            physical_trace=trace)
    return dict(selections=chosen,candidates=details,
                scope='One predictor step spans five environment actions; oracle-history failure is not proof of encoder information loss. No contact claim from object displacement.')


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ('input','reference','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--physical-run',type=Path,help='Optional matching physical replays for residual case review')
    p.add_argument('--bank-mode',choices=['mixed','final'],default='mixed')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    try:
        ref=json.loads(args.reference.read_text());reference={s['scene']:s for s in ref['scenes']}
        records={};hashes=[]
        for path in sorted(args.input.glob('shard-*/scene-*.json')):
            raw=path.read_bytes();s=json.loads(raw);i=s['scene']
            assert i not in records and s['completed'] and s['free_rollout_reproduced'] and s['first_step_equal']
            records[i]=s['rows'];hashes.append(dict(path=path.relative_to(args.input).as_posix(),sha256=hashlib.sha256(raw).hexdigest()))
        assert set(records)==set(reference),'Incomplete scene set'
        for rows in records.values():
            count=63 if args.bank_mode=='mixed' else 300
            assert len(rows)==count*5
            names={r['candidate'] for r in rows}
            assert len(names)==count
            assert ('expert' in names)==(args.bank_mode=='mixed')
            assert len({(r['candidate'],r['step']) for r in rows})==count*5
            assert all(r['step'] in HORIZONS and np.isfinite(r['teacher_goal_cost']) and np.isfinite(r['teacher_prediction_error']) for r in rows)
        groups={}
        for group in (('without_expert','with_expert') if args.bank_mode=='mixed' else ('without_expert',)):
            hs={}
            for h in HORIZONS:
                scenes=[]
                for i,rows in sorted(records.items()):
                    rr=[r for r in rows if r['step']==h and (group=='with_expert' or r['candidate']!='expert')]
                    a,b,d=(np.array([r[k] for r in rr]) for k in ('predicted_goal_cost','teacher_goal_cost','actual_distance_m'))
                    actual=np.array([r['actual_goal_cost'] for r in rr])
                    free,forced,real=selection(a,d),selection(b,d),selection(actual,d)
                    if group=='without_expert':
                        rh=reference[i]['horizons'][str(h)]
                        expected=rh['full']['p_success'] if 'full' in rh else rh['selections']['predicted']['success']
                        assert free['success']==expected
                    if h==5: assert free['success']==forced['success']
                    rank=compare_candidate_costs(b,actual,d)['predicted_vs_realized_spearman']
                    scenes.append(dict(scene=i,free_success=free['success'],teacher_success=forced['success'],realized_success=real['success'],
                        free_error=float(np.mean([r['prediction_error'] for r in rr])),
                        teacher_error=float(np.mean([r['teacher_prediction_error'] for r in rr])),
                        teacher_spearman=rank,teacher_choices=[rr[j]['candidate'] for j in forced['indices']],
                        free_distance_m=free['distance_m'],teacher_distance_m=forced['distance_m']))
                hs[str(h)]=dict(scenes=scenes,free_success=sum(r['free_success'] for r in scenes),
                    teacher_success=sum(r['teacher_success'] for r in scenes),realized_success=sum(r['realized_success'] for r in scenes),
                    free_error_mean=float(np.mean([r['free_error'] for r in scenes])),
                    teacher_error_mean=float(np.mean([r['teacher_error'] for r in scenes])),
                    teacher_spearman_mean=float(np.mean([r['teacher_spearman'] for r in scenes if r['teacher_spearman'] is not None])),
                    success_gain=paired_ci([r['teacher_success']-r['free_success'] for r in scenes]),
                    error_change=paired_ci([r['teacher_error']-r['free_error'] for r in scenes]))
            groups[group]=hs
        end=groups['without_expert']['25']['scenes']
        focus=[s for s in end if reference[s['scene']]['group']=='prediction_failure_realized_success']
        result=dict(complete=True,scene_count=len(records),bank_mode=args.bank_mode,groups=groups,
            prediction_rescue_group=dict(n=len(focus),teacher_success=sum(s['teacher_success'] for s in focus),
                remaining=[s['scene'] for s in focus if s['teacher_success']<1]),
            gained=[s['scene'] for s in end if s['teacher_success']>s['free_success']],
            lost=[s['scene'] for s in end if s['teacher_success']<s['free_success']],
            interpretation='Oracle candidate-specific history, not deployable planning or pure local-dynamics error isolation.',
            input_hashes=hashes,reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            helper_sha256=hashlib.sha256(Path(__file__).with_name('analyze_cube_selection_mechanism.py').read_bytes()).hexdigest(),
            python=platform.python_version(),numpy=np.__version__,
            git_revision=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip() or None,
            git_status=subprocess.run(['git','status','--short'],capture_output=True,text=True).stdout.strip() or None)
        if args.physical_run:
            focus_ids=sorted(set(result['prediction_rescue_group']['remaining']+result['lost']))
            reviews={}
            for i in focus_ids:
                dirs=[d for d in (args.physical_run/f'scene-{i:03d}').glob('replay-*')
                      if (d/'result.json').exists() and json.loads((d/'result.json').read_text()).get('completed')]
                assert len(dirs)==1
                path=dirs[0]/'physical_states.json';raw=path.read_bytes()
                reviews[str(i)]=review_case(records[i],json.loads(raw))
                result['input_hashes'].append(dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest()))
            result['residual_case_review']=reviews
        (args.output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps({**{k:result[k] for k in ('prediction_rescue_group','gained','lost')},
                         'horizons':{h:{k:v for k,v in r.items() if k!='scenes'} for h,r in groups['without_expert'].items()}},indent=2))
    except Exception:
        import traceback
        (args.output/'failure.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
