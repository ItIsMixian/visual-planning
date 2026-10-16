"""Diagnose frozen residual corrections at privileged candidate-pair margins."""
import argparse,datetime,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from calibrate_cube_cost_residual import load
from cube_score_interventions import outcome


def pair_margin(full,truth_delta,learned_delta):
    oracle=full+truth_delta; i=int(np.argmin(full)); j=int(np.argmin(oracle))
    gap=float(full[j]-full[i]); gain=float(truth_delta[i]-truth_delta[j]); learned=float(learned_delta[i]-learned_delta[j])
    return {'baseline_candidate':i,'oracle_candidate':j,'changed':i!=j,'gap':gap,'true_gain':gain,'learned_gain':learned,'direction_correct':learned>0,'crosses_margin':learned>gap,'gain_ratio':learned/gain if gain>0 else None,'baseline_ties':int(np.sum(full==full.min())),'oracle_ties':int(np.sum(oracle==oracle.min()))}


def summarize(rows):
    out={'n':len(rows),'direction_correct':sum(r['direction_correct'] for r in rows),'crosses_margin':sum(r['crosses_margin'] for r in rows)}
    for key in ['gap','true_gain','learned_gain','gain_ratio']:
        v=[r[key] for r in rows if r[key] is not None]
        out[key+'_q25_q50_q75']=np.quantile(v,[.25,.5,.75]).tolist() if v else None
    return out


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['run','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args(); config=json.loads(a.protocol.read_text()); a.output.mkdir(exist_ok=False,parents=True); results={}
    for cohort,dirname in [('dev','residual-fit-001'),('other','residual-transfer-001')]:
        results[cohort]={}
        for head in config['heads']:
            scenes=load(a.run/'cost-maps',cohort,head)
            with np.load(a.run/dirname/(head+'-predictions.npz')) as z:
                assert np.array_equal(z['scene'],[s['scene'] for s in scenes]); predictions=z['normalized_residual'].copy()
            records=[]
            for s,pred in zip(scenes,predictions):
                true=(s['truth']-s['head'])*(64/224)**2 if s['eligible'] else np.zeros(62)
                learned=pred*s['scale']*(64/224)**2
                r=pair_margin(s['full'],true,learned)
                r.update(scene=s['scene'],baseline_success=outcome(s['full'],s['labels']),oracle_success=outcome(s['full']+true,s['labels']),learned_success=outcome(s['full']+learned,s['labels']))
                records.append(r)
            changed=[r for r in records if r['changed']]
            rescued=[r for r in changed if r['baseline_success']==0 and r['oracle_success']==1]
            results[cohort][head]={'changed':summarize(changed),'oracle_rescued':summarize(rescued),'scenes_with_ties':sum(r['baseline_ties']>1 or r['oracle_ties']>1 for r in records),'rows':records}
    result={'completed':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol':config,'protocol_sha256':hashlib.sha256(a.protocol.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),'numpy_version':np.__version__,'prediction_hashes':{str(p.relative_to(a.run)):hashlib.sha256(p.read_bytes()).hexdigest() for d in ['residual-fit-001','residual-transfer-001'] for p in (a.run/d).glob('*predictions.npz')},'results':results}
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({c:{h:{k:v for k,v in r.items() if k!='rows'} for h,r in heads.items()} for c,heads in results.items()},indent=2))


if __name__=='__main__':main()
