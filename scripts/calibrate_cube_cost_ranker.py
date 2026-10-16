"""Three-parameter fixed-pool reranker with grouped nested cross-validation.

World-model weights are never modified. Outcomes from the target cohort are
only read by the separate apply command after the model artifact is frozen.
"""
import argparse,datetime,hashlib,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from cube_score_interventions import outcome
from analyze_cube_cost_blends import effects

KEYS=['original','token_keep_goal64','token_keep_control64']
PRIOR=np.array([1.,0.,0.])


def load(root,identity_root=None):
    scenes=[]
    for folder in sorted(root.glob('scene-*')):
        m=json.loads((folder/'result.json').read_text());assert m['completed']
        with np.load(folder/'scores.npz') as z:
            x=np.column_stack([(rankdata(z[k],method='average')-1)/61 for k in KEYS]);y=z['success'].astype(bool)
            assert x.shape==(62,3) and y.shape==(62,) and np.isfinite(x).all()
            baseline=outcome(z['original'],y);assert outcome(x@PRIOR,y)==baseline
        episode=m['scene']
        if identity_root:
            matches=list(identity_root.glob(f"worker-*/scene-{m['scene']:03d}/result.json"));assert len(matches)==1
            identity=json.loads(matches[0].read_text());assert (m['row'],m['action_sha256'])==(identity['row'],identity['action_sha256']);episode=identity['original_episode']
        scenes.append(dict(scene=m['scene'],episode=episode,x=x,y=y,baseline=baseline,eligible=m['region']['eligible'],sha256=hashlib.sha256((folder/'scores.npz').read_bytes()).hexdigest()))
    return scenes


def pairs(scenes,ids):
    blocks=[];weights=[]
    for i in ids:
        s=scenes[i]
        if not s['eligible'] or not s['y'].any() or s['y'].all():continue
        positive=s['x'][s['y']];negative=s['x'][~s['y']]
        d=(negative[:,None,:]-positive[None,:,:]).reshape(-1,3)
        blocks.append(d);weights.append(np.full(len(d),1/len(d)))
    if not blocks:raise ValueError('No informative training scenes')
    return np.concatenate(blocks),np.concatenate(weights)/len(blocks)


def fit_ranker(d,weights,penalty,nonnegative):
    def fun(w):
        margin=d@w;loss=float(weights@np.logaddexp(0,-margin)+.5*penalty*np.square(w-PRIOR).sum())
        gradient=-(d.T@(weights*expit(-margin)))+penalty*(w-PRIOR)
        return loss,gradient
    fit=minimize(fun,PRIOR.copy(),jac=True,method='L-BFGS-B',bounds=[(0,None)]*3 if nonnegative else None,options={'maxiter':500,'ftol':1e-12,'gtol':1e-8})
    if not fit.success:raise RuntimeError(str(fit.message))
    return fit.x,{'objective':float(fit.fun),'iterations':int(fit.nit),'converged':True}


def evaluate(scenes,ids,w):
    return np.array([outcome(scenes[i]['x']@w,scenes[i]['y']) if scenes[i]['eligible'] else scenes[i]['baseline'] for i in ids])


def folds(scenes,ids,k,seed):
    groups=sorted(set(scenes[i]['episode'] for i in ids));np.random.default_rng(seed).shuffle(groups)
    mapping={ep:j%k for j,ep in enumerate(groups)}
    return np.array([mapping[scenes[i]['episode']] for i in ids])


def cv_grid(scenes,ids,assignment,grid):
    predictions=np.empty((len(ids),len(grid)))
    for fold in sorted(set(assignment.tolist())):
        train=ids[assignment!=fold];test=ids[assignment==fold]
        assert set(scenes[i]['episode'] for i in train).isdisjoint(scenes[i]['episode'] for i in test)
        d,wt=pairs(scenes,train)
        for j,param in enumerate(grid):
            w,_=fit_ranker(d,wt,param['lambda'],param['nonnegative']);predictions[assignment==fold,j]=evaluate(scenes,test,w)
    return predictions


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('mode',choices=['fit','apply'])
    for name in ['data','output']:ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--identity-root',type=Path);ap.add_argument('--protocol',type=Path);ap.add_argument('--frozen',type=Path)
    a=ap.parse_args();scenes=load(a.data,a.identity_root);ids=np.arange(len(scenes));baseline=np.array([s['baseline'] for s in scenes]);a.output.mkdir(exist_ok=False,parents=True)
    ix=np.random.default_rng(20261018).integers(0,len(ids),(10000,len(ids)))
    if a.mode=='apply':
        assert a.frozen;frozen=json.loads(a.frozen.read_text());w=np.array(frozen['weights']);values=evaluate(scenes,ids,w)
        result={'scope':'single frozen development-selected reranker; target not used for selection','frozen_sha256':hashlib.sha256(a.frozen.read_bytes()).hexdigest(),'weights':w.tolist(),'scenes':len(ids),'baseline':float(baseline.sum()),'result':effects(values,baseline,ix),'rows':[{'scene':s['scene'],'success':float(v),'baseline':s['baseline']} for s,v in zip(scenes,values)]}
    else:
        assert a.protocol and a.identity_root and len(scenes)==193
        config=json.loads(a.protocol.read_text());grid=config['grid'];outer=folds(scenes,ids,5,20261017);nested=np.empty(len(ids));outer_fits=[]
        for fold in range(5):
            train=ids[outer!=fold];test=ids[outer==fold];inner=folds(scenes,train,3,20261018+fold)
            scores=cv_grid(scenes,train,inner,grid);best=int(np.argmax(scores.mean(0)));d,wt=pairs(scenes,train);w,info=fit_ranker(d,wt,grid[best]['lambda'],grid[best]['nonnegative']);nested[outer==fold]=evaluate(scenes,test,w)
            outer_fits.append({'fold':fold,'selected':grid[best],'weights':w.tolist(),'fit':info})
        cv=cv_grid(scenes,ids,outer,grid);best=int(np.argmax(cv.mean(0)));d,wt=pairs(scenes,ids);w,info=fit_ranker(d,wt,grid[best]['lambda'],grid[best]['nonnegative'])
        frozen={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'weights':w.tolist(),'selected':grid[best],'features':KEYS,'normalization':'average ranks minus1 divided by61; missinggoal retains baseline','protocol_sha256':hashlib.sha256(a.protocol.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'training_scenes':len(ids),'input_sha256':{str(s['scene']):s['sha256'] for s in scenes},'fit':info}
        (a.output/'frozen-model.json').write_text(json.dumps(frozen,indent=2))
        result={'baseline':float(baseline.sum()),'nested_oof':effects(nested,baseline,ix),'outer_fits':outer_fits,'grid_cv':[{'parameters':param,'performance':effects(cv[:,j],baseline,ix)} for j,param in enumerate(grid)],'selected':grid[best],'weights':w.tolist(),'full_fit_in_sample':effects(evaluate(scenes,ids,w),baseline,ix),'rows':[{'scene':s['scene'],'fold':int(outer[i]),'nested_success':float(nested[i]),'baseline':s['baseline']} for i,s in enumerate(scenes)],'scope':'Exploratory nestedCV, conditional intervals; previously used development data; no independent confirmation'}
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['rows','outer_fits','grid_cv']},indent=2))


if __name__=='__main__':main()
