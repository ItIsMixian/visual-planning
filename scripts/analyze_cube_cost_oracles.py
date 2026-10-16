"""Privileged realized-cost replacements, not deployable scoring improvements."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from cube_token_region_scores import patch_weights
from cube_score_interventions import outcome
from analyze_cube_cost_blends import effects


def replacements(p,e,goal,control):
    if p.shape!=e.shape or p.shape[-2:]!=(16,16):raise ValueError('Unpaired cost maps')
    if not np.isclose(goal.sum(),control.sum()):raise ValueError('Areas differ')
    if np.any(goal<0) or np.any(goal>1) or np.any(control<0) or np.any(control>1):raise ValueError('Invalid weights')
    mean=lambda x:x.mean((-2,-1))
    return {'P':mean(p),'true_goal':mean(p*(1-goal)+e*goal),'true_control':mean(p*(1-control)+e*control),
            'true_outside_goal':mean(e*(1-goal)+p*goal),'true_outside_control':mean(e*(1-control)+p*control),'E':mean(e)}


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['maps','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False);all_results={}
    for cohort,n in [('dev',193),('other',351)]:
        rows=[];output=a.output/cohort;output.mkdir()
        folders=sorted((a.maps/(cohort+'_P')).glob('scene-*'));assert len(folders)==n
        for folder in folders:
            counterpart=a.maps/(cohort+'_E')/folder.name;m=json.loads((folder/'result.json').read_text());em=json.loads((counterpart/'result.json').read_text());assert (m['scene'],m['row'],m['action_sha256'],m['region'])==(em['scene'],em['row'],em['action_sha256'],em['region'])
            with np.load(folder/'cost-map.npz') as p,np.load(counterpart/'cost-map.npz') as e:
                assert np.array_equal(p['success'],e['success']);labels=p['success'].copy();reg=m['region']
                w=patch_weights(reg['goal_box']) if reg['eligible'] else np.zeros((16,16));v=patch_weights(reg['control_box']) if reg['eligible'] else np.zeros((16,16));costs=replacements(p['cost_map'],e['cost_map'],w,v)
                assert np.array_equal(np.flatnonzero(costs['P']==costs['P'].min()),np.flatnonzero(p['original']==p['original'].min()))
                assert np.array_equal(np.flatnonzero(costs['E']==costs['E'].min()),np.flatnonzero(e['original']==e['original'].min()))
            np.savez_compressed(output/(folder.name+'.npz'),**costs,success=labels)
            rows.append({'scene':m['scene'],'eligible':reg['eligible'],'outcomes':{k:outcome(v,labels) for k,v in costs.items()},'selected':{k:np.flatnonzero(v==v.min()).tolist() for k,v in costs.items()}})
        ix=np.random.default_rng(20261019).integers(0,n,(10000,n));values={k:np.array([x['outcomes'][k] for x in rows]) for k in rows[0]['outcomes']}
        summary={k:effects(v,values['P'],ix) for k,v in values.items()}
        contrast={}
        for name,d in {'goal_minus_control':values['true_goal']-values['true_control'],'goal_replacement_order_interaction':values['true_goal']-values['P']-(values['E']-values['true_outside_goal'])}.items():contrast[name]={'pp':float(d.mean()*100),'ci95pp':(np.quantile(d[ix].mean(1),[.025,.975])*100).tolist()}
        all_results[cohort]={'n':n,'summary':summary,'contrasts':contrast,'rows':rows};print(cohort,json.dumps({'summary':summary,'contrasts':contrast},indent=2))
    (a.output/'result.json').write_text(json.dumps({'protocol_sha256':hashlib.sha256(a.protocol.read_bytes()).hexdigest(),'scope':'true future latent costs are privileged, not physical optimal costs; nonlinear selection effects are not additive causal attributions','cohorts':all_results},indent=2))


if __name__=='__main__':main()
