"""Grouped decision-supervised calibration on frozen prediction-only features."""
import argparse,datetime,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from scipy.stats import rankdata
from calibrate_cube_cost_residual import load
from calibrate_cube_cost_ranker import folds
from cube_score_interventions import outcome
from analyze_cube_cost_blends import effects


def base_utility(s):return -(rankdata(s['full'],method='average')-1)/61


def loss_gradient(w,x,base,target,penalty):
    logits=base+np.einsum('ncd,d->nc',x,w)
    loss=np.mean(logsumexp(logits,axis=1)-(target*logits).sum(1))+.5*penalty*(w@w)
    gradient=np.einsum('ncd,nc->d',x,softmax(logits,axis=1)-target)/len(x)+penalty*w
    return float(loss),gradient


def fit(rows,ids,penalty):
    valid=[i for i in ids if rows[i]['eligible'] and rows[i]['labels'].any() and not rows[i]['labels'].all()]
    x=np.array([rows[i]['x'] for i in valid]);rms=np.sqrt(np.mean(x*x,axis=(0,1)));rms[rms==0]=1;x=x/rms
    base=np.array([base_utility(rows[i]) for i in valid]);y=np.array([rows[i]['labels'] for i in valid],dtype=float);target=y/y.sum(1,keepdims=True)
    w=np.zeros(x.shape[-1]);info={'informative_scenes':len(valid)}
    if penalty!='zero':
        result=minimize(loss_gradient,w,args=(x,base,target,float(penalty)),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10,'gtol':1e-6})
        if not result.success:raise RuntimeError(result.message)
        w=result.x;info.update(iterations=int(result.nit),objective=float(result.fun))
    return dict(weights=w.tolist(),rms=rms.tolist(),penalty=penalty,fit=info)


def predict(rows,ids,model):
    return np.array([base_utility(rows[i])+(rows[i]['x']/np.array(model['rms'])@np.array(model['weights']) if rows[i]['eligible'] else 0) for i in ids])


def values(rows,ids,u):return np.array([outcome(-v,rows[i]['labels']) for i,v in zip(ids,u)])


def cv(rows,ids,assignment,grid):
    scores=np.zeros((len(ids),len(grid)))
    for fold in sorted(set(assignment)):
        train=ids[assignment!=fold];test=ids[assignment==fold]
        assert set(rows[i]['episode'] for i in train).isdisjoint(rows[i]['episode'] for i in test)
        for j,p in enumerate(grid):scores[assignment==fold,j]=values(rows,test,predict(rows,test,fit(rows,train,p)))
    return scores.mean(0)


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('mode',choices=['fit','apply'])
    for name in ['run','protocol','output']:ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--identity-root',type=Path);ap.add_argument('--frozen',type=Path)
    a=ap.parse_args();c=json.loads(a.protocol.read_text());ph=hashlib.sha256(a.protocol.read_bytes()).hexdigest();a.output.mkdir(exist_ok=False,parents=True)
    frozen=json.loads(a.frozen.read_text()) if a.mode=='apply' else None
    if frozen:assert frozen['protocol_sha256']==ph
    models={};results={};inputs={}
    for head in c['heads']:
        rows=load(a.run/'cost-maps','dev' if a.mode=='fit' else 'other',head,a.identity_root,'local_plus_channels',a.run/'channels');ids=np.arange(len(rows));baseline=np.array([outcome(s['full'],s['labels']) for s in rows]);inputs[head]=[dict(scene=s['scene'],hashes=s['input_hashes']) for s in rows]
        ix=np.random.default_rng(c['bootstrap_seed']).integers(0,len(ids),(c['bootstrap'],len(ids)))
        if a.mode=='fit':
            assert a.identity_root;outer=folds(rows,ids,5,c['outer_seed']);u=np.zeros((len(ids),62));details=[]
            for f in range(5):
                train=ids[outer!=f];test=ids[outer==f];score=cv(rows,train,folds(rows,train,3,c['inner_seed_base']+f),c['grid']);p=c['grid'][int(np.argmax(score))];model=fit(rows,train,p);u[outer==f]=predict(rows,test,model);details.append(dict(fold=f,selected=p,cv_success_mean=score.tolist(),fit=model['fit']));print(head,'fold',f,'done',flush=True)
            score=cv(rows,ids,outer,c['grid']);p=c['grid'][int(np.argmax(score))];models[head]=fit(rows,ids,p);results[head]=dict(selected=p,outer_fits=details,final_cv_success_mean=score.tolist())
        else:u=predict(rows,ids,frozen['models'][head]);results[head]={}
        v=values(rows,ids,u);results[head].update(baseline=float(baseline.sum()),performance=effects(v,baseline,ix));np.savez_compressed(a.output/(head+'-utilities.npz'),scene=[s['scene'] for s in rows],utilities=u,success=v,baseline=baseline)
    provenance=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=ph,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),git_status=subprocess.check_output(['git','status','--porcelain'],text=True),numpy_version=np.__version__,inputs=inputs)
    if a.mode=='fit':(a.output/'frozen-model.json').write_text(json.dumps(dict(provenance,models=models),indent=2))
    else:provenance['frozen_sha256']=hashlib.sha256(a.frozen.read_bytes()).hexdigest()
    (a.output/'result.json').write_text(json.dumps(dict(provenance,completed=True,heads=results),indent=2));print(json.dumps(results,indent=2))


if __name__=='__main__':main()
