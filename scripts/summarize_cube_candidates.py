"""Compare fixed candidate rankings within each scene; descriptive, not population inference."""
import argparse
import json
from pathlib import Path


def summarize(run):
    records=json.loads((run/'measurements.json').read_text(encoding='utf-8'))
    config=json.loads((run/'config.json').read_text(encoding='utf-8'))
    assert json.loads((run/'result.json').read_text())['completed']
    assert len(records)==len(config['scene_ids'])*len(config['candidates'])*5
    finals=[r for r in records if r['step']==25]
    rows=[]
    for scene in config['scene_ids']:
        c={r['candidate']:r for r in finals if r['scene']==scene}
        assert set(c)==set(config['candidates'])
        learned,expert=c['learned'],c['expert']
        p=min(c,key=lambda n:c[n]['predicted_goal_cost'])
        a=min(c,key=lambda n:c[n]['actual_goal_cost'])
        physical=min(c,key=lambda n:c[n]['actual_distance_m'])
        rows.append({'scene':scene,'learned':learned,'expert':expert,
            'expert_predicted_better_than_learned':expert['predicted_goal_cost']<learned['predicted_goal_cost'],
            'expert_actual_latent_better_than_learned':expert['actual_goal_cost']<learned['actual_goal_cost'],
            'predicted_top':p,'predicted_top_success':c[p]['success_by_step'],
            'actual_latent_top':a,'actual_latent_top_success':c[a]['success_by_step'],
            'physical_top':physical,'physical_top_success':c[physical]['success_by_step'],
            'candidate_success':{n:c[n]['success_by_step'] for n in c}})
    groups={}
    for name,subset in [('failures',rows[:-2]),('controls',rows[-2:]),('all',rows)]:
        groups[name]={'n':len(subset),'predicted_top_successes':sum(r['predicted_top_success'] for r in subset),
            'actual_latent_top_successes':sum(r['actual_latent_top_success'] for r in subset),
            'physical_top_successes':sum(r['physical_top_success'] for r in subset),
            'candidate_successes':{n:sum(r['candidate_success'][n] for r in subset) for n in config['candidates']},
            'expert_predicted_better':sum(r['expert_predicted_better_than_learned'] for r in subset),
            'expert_actual_latent_better':sum(r['expert_actual_latent_better_than_learned'] for r in subset)}
    result={'groups':groups,'scenes':rows,'caution':'Post-hoc 9 failures + 2 controls; privileged expert candidates; not a new policy success rate'}
    (run/'ranking_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(groups,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('run',type=Path);summarize(p.parse_args().run)
