"""Predeclared scalar cost mixtures; development selection and grouped cross-fit."""
import argparse,datetime,hashlib,json
from pathlib import Path
import numpy as np
from cube_score_interventions import outcome


def choose_alpha(outcomes):
    x=np.asarray(outcomes)
    if x.ndim!=2 or len(x)==0 or not np.isfinite(x).all():raise ValueError('Invalid training outcomes')
    return int(np.argmax(x.mean(0)))  # sorted alphas: smallest wins exact ties


def crossfit(outcomes,folds):
    outcomes=np.asarray(outcomes);folds=np.asarray(folds)
    if len(outcomes)!=len(folds):raise ValueError('Unpaired fold assignments')
    predictions=np.empty(len(outcomes));choices={}
    for fold in sorted(set(folds.tolist())):
        test=folds==fold;index=choose_alpha(outcomes[~test]);choices[int(fold)]=index
        predictions[test]=outcomes[test,index]
    return predictions,choices


def effects(values,baseline,indices):
    d=np.asarray(values)-baseline
    return {'success_sum':float(np.sum(values)),'rescued':float(np.maximum(d,0).sum()),'damaged':float(np.maximum(-d,0).sum()),'delta_pp':float(d.mean()*100),'ci95_pp':(np.quantile(d[indices].mean(1),[.025,.975])*100).tolist()}


def main():
    ap=argparse.ArgumentParser(__doc__)
    for name in ['p','t','e','identity_root','protocol','output']:ap.add_argument('--'+name.replace('_','-'),type=Path,required=True)
    a=ap.parse_args();c=json.loads(a.protocol.read_text());alphas=c['alphas'];assert alphas==sorted(alphas) and alphas[0]==0 and alphas[-1]==1
    ids=sorted(int(p.name.split('-')[-1]) for p in a.p.glob('scene-*'));assert len(ids)==193
    matrices={};episodes=[];provenance={}
    for model,root in [('P',a.p),('T',a.t),('E',a.e)]:
        values=[];identities=[]
        for sid in ids:
            folder=root/f'scene-{sid:03d}';m=json.loads((folder/'result.json').read_text());identities.append((m['row'],m['action_sha256']))
            with np.load(folder/'scores.npz') as z:
                full=z['original']/256;region=z['token_keep_goal64'];labels=z['success']
                values.append([outcome((1-alpha)*full+alpha*region,labels) for alpha in alphas])
            provenance[str(folder/'scores.npz')]=hashlib.sha256((folder/'scores.npz').read_bytes()).hexdigest()
        if model=='P':reference=identities
        else:assert identities==reference
        matrices[model]=np.array(values)
    for sid in ids:
        hits=list(a.identity_root.glob(f'worker-*/scene-{sid:03d}/result.json'));assert len(hits)==1
        m=json.loads(hits[0].read_text());assert (m['row'],m['action_sha256'])==reference[ids.index(sid)]
        episodes.append(m['original_episode'])
    groups=sorted(set(episodes));rng=np.random.default_rng(20261017);rng.shuffle(groups);assignment={ep:i%5 for i,ep in enumerate(groups)};folds=np.array([assignment[e] for e in episodes])
    indices=np.random.default_rng(20261017).integers(0,len(ids),(10000,len(ids)))
    report={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol_sha256':hashlib.sha256(a.protocol.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scenes':len(ids),'unique_episodes':len(groups),'alphas':alphas,'models':{}}
    for model,values in matrices.items():report['models'][model]={str(alpha):effects(values[:,i],values[:,0],indices) for i,alpha in enumerate(alphas)}
    index=choose_alpha(matrices['P']);pred,choices=crossfit(matrices['P'],folds)
    report.update(selected_alpha=alphas[index],selection_scope='P development only; do not interpret selected in-sample CI as confirmation',crossfit={'fold_alpha':{str(k):alphas[v] for k,v in choices.items()},'outcome':effects(pred,matrices['P'][:,0],indices),'interval_scope':'conditional on fixed fold-trained selectors; exploratory'},rows=[{'scene':sid,'episode':episodes[i],'fold':int(folds[i]),'P_outcomes':matrices['P'][i].tolist(),'P_crossfit':float(pred[i])} for i,sid in enumerate(ids)],input_sha256=provenance)
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ['selected_alpha','crossfit','models']},indent=2))


if __name__=='__main__':main()
