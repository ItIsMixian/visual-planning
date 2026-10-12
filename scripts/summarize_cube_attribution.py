"""Paired within-bank attribution, with/without privileged expert candidates."""
import argparse
import json
from pathlib import Path
import numpy as np
from candidate_diagnostics import compare_candidate_costs


def scene_summary(rows):
    p=np.array([x['predicted_goal_cost'] for x in rows]);a=np.array([x['actual_goal_cost'] for x in rows])
    d=np.array([x['actual_distance_m'] for x in rows]);success=d<=.04
    result=compare_candidate_costs(p,a,d)
    result.update(scene=rows[0]['scene'],candidates=[x['candidate'] for x in rows],
                  bank_has_endpoint_success=bool(success.any()),
                  bank_has_anytime_success=any(x['success_by_step'] for x in rows),
                  predicted_selected_success=float(success[p==p.min()].mean()),
                  realized_selected_success=float(success[a==a.min()].mean()))
    return result


def summarize(bank,output):
    manifest=json.loads((bank/'manifest.json').read_text());records=[]
    for batch in manifest['batches']:
        folder=output/batch['name']
        assert json.loads((folder/'result.json').read_text())['completed']
        cfg=json.loads((folder/'config.json').read_text())
        assert cfg['bank_sha256']==batch['actions_sha256'] and cfg['bank_config_sha256']==batch['config_sha256']
        measurements=json.loads((folder/'measurements.json').read_text())
        assert len(measurements)==len(cfg['scene_ids'])*16*5
        records.extend(measurements)
    final=[r for r in records if r['step']==25]; ids=sorted({r['scene'] for r in final})
    assert len(ids)==193
    groups={}
    for name,include_expert in [('without_expert',False),('with_expert',True)]:
        scenes=[]
        for scene in ids:
            rows=[r for r in final if r['scene']==scene and (include_expert or r['candidate']!='expert')]
            assert len(rows)==(16 if include_expert else 15) and len({r['candidate'] for r in rows})==len(rows)
            scenes.append(scene_summary(rows))
        delta=np.array([s['realized_selected_success']-s['predicted_selected_success'] for s in scenes])
        rng=np.random.default_rng(20261013)
        boots=delta[rng.integers(0,193,(10000,193))].mean(1)
        groups[name]={'n':193,'bank_endpoint_success_rate':np.mean([s['bank_has_endpoint_success'] for s in scenes]),
            'predicted_selected_success_rate':np.mean([s['predicted_selected_success'] for s in scenes]),
            'realized_selected_success_rate':np.mean([s['realized_selected_success'] for s in scenes]),
            'realized_minus_predicted':float(delta.mean()),'paired_episode_bootstrap_95ci':np.quantile(boots,[.025,.975]).tolist(),
            'no_successful_candidate':sum(not s['bank_has_endpoint_success'] for s in scenes),
            'realized_selection_better_scenes':int((delta>0).sum()),'predicted_selection_better_scenes':int((delta<0).sum()),
            'predicted_mean_regret_m':np.mean([s['predicted_selection']['physical_regret_mean'] for s in scenes]),
            'realized_mean_regret_m':np.mean([s['realized_selection']['physical_regret_mean'] for s in scenes]),'scenes':scenes}
    return {'complete':True,'independent_episodes':193,'candidate_trajectories':193*16,
            'scope':'Retrospective fixed-bank diagnostic, not a policy evaluation; training isolation unverified',
            'primary_endpoint':'distance after 25 raw steps <= 0.04 m; exact score ties averaged',
            'interpretation':'Realized features remove rollout prediction error but retain encoder and distance. Residual errors do not distinguish metric from representation.',
            'groups':groups}


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); print(json.dumps(summarize(a.bank,a.output),indent=2))
