"""Review all seven residual cases and all 75 endpoint-empty candidate banks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--analysis',type=Path,required=True)
    a=p.parse_args(); out=a.evidence
    analysis=json.loads(a.analysis.read_text())
    final=analysis['groups']['without_expert']['25']['scenes']
    raw=json.loads((out/'physical_states.json').read_text())
    rows=[r for group in raw for r in group]
    states={(r['scene'],r['candidate'],r['step']):r for r in rows}
    assert len(states)==len(rows)==193*16*25
    histories=json.loads((out/'history50.json').read_text())
    assert len(histories)==193*6
    byscene={s['scene']:[h for h in histories if h['cohort_scene']==s['scene']] for s in final}
    for group in byscene.values():
        assert len(group)==6 and len({(h['row'],h['episode'],h['reset_seed']) for h in group})==1
    names=next(iter(final))['candidate_count']
    candidates=sorted({r['candidate'] for r in rows if r['candidate']!='expert'})
    no=[]; cases=[]
    for s in final:
        scene=s['scene']
        physical25={c:[states[scene,c,t]['distance_m'] for t in range(1,26)] for c in candidates}
        if not s['bank_success']:
            assert all(v[-1]>.04 for v in physical25.values())
            physical_early=any(min(v)<=.04 for v in physical25.values())
            traces=byscene[scene]
            early=any(any(h['success_trace'][:25]) for h in traces)
            late=any(any(h['success_trace'][25:]) for h in traces)
            no.append(dict(scene=scene,physical_anytime25=physical_early,history_anytime25=early,
                           history_anytime50=early or late,history_late_success=late,
                           category='success_before25_then_endpoint_fail' if physical_early else
                           ('history_success_only_after25' if late else 'no_observed_success_through50'),
                           best_endpoint_m=min(v[-1] for v in physical25.values()),
                           history_first_successes={h['arm_seed']:h['first_success_step'] for h in traces}))
        if 'residual_candidates' not in s: continue
        records=s['residual_candidates']; selected=[r for r in records if r['selected_by_realized']]
        assert len(selected)==1
        bad=selected[0]; good=min((r for r in records if r['endpoint_success']),key=lambda r:r['actual_goal_cost'])
        trace=physical25[bad['candidate']]
        cases.append(dict(scene=scene,selected=bad,successful_comparator=good,
                          selected_physical_success_steps=[t+1 for t,d in enumerate(trace) if d<=.04],
                          selected_min_distance_m=min(trace),selected_endpoint_m=trace[-1],
                          trajectory=[states[scene,bad['candidate'],t] for t in range(1,26)]))
    assert len(no)==75 and len(cases)==7
    result=dict(no_solution_count=75,categories={k:sum(r['category']==k for r in no) for k in
                ('success_before25_then_endpoint_fail','history_success_only_after25','no_observed_success_through50')},
                no_solution_scenes=no,residual_cases=cases,
                source_hashes={f:hashlib.sha256((out/f).read_bytes()).hexdigest() for f in
                               ('physical_states.json','history50.json','case_images.npz')})
    with (out/'review.json').open('x',encoding='utf-8') as f: json.dump(result,f,indent=2)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    with np.load(out/'case_images.npz',allow_pickle=False) as images:
        for case in cases:
            i=case['scene'];bad=case['selected'];good=case['successful_comparator']
            canvas=Image.new('RGB',(5*224,2*264),'white');draw=ImageDraw.Draw(canvas)
            top=[('Initial',images[f's{i}_initial_pixels']),('Goal',images[f's{i}_goal_pixels']),
                 (f"Selected: {bad['candidate']}",images[f"s{i}_{bad['candidate']}_pixels"][-1]),
                 (f"Success: {good['candidate']}",images[f"s{i}_{good['candidate']}_pixels"][-1]),
                 ('Expert endpoint',images[f's{i}_expert_pixels'][-1])]
            for col,(label,img) in enumerate(top):
                canvas.paste(Image.fromarray(img.astype('uint8')),(col*224,40));draw.text((col*224+4,4),label,fill='black',font=font)
            for col,img in enumerate(images[f"s{i}_{bad['candidate']}_pixels"]):
                t=(col+1)*5;d=states[i,bad['candidate'],t]['distance_m']*100
                canvas.paste(Image.fromarray(img.astype('uint8')),(col*224,304))
                draw.text((col*224+4,270),f't={t}, distance={d:.2f} cm',fill='black',font=font)
            canvas.save(out/f'case-{i:03d}.png')
    print(json.dumps({'categories':result['categories'],'cases':[{k:c[k] for k in
         ('scene','selected_physical_success_steps','selected_min_distance_m','selected_endpoint_m')} for c in cases]},indent=2))


if __name__=='__main__':main()
