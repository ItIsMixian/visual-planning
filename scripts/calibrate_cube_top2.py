"""Binary top-two comparator; no label-dependent inference gate."""
import argparse,datetime,hashlib,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from calibrate_cube_cost_residual import load
from calibrate_cube_cost_ranker import folds
from cube_score_interventions import outcome
from analyze_cube_cost_blends import effects


def prepare(rows):
    for s in rows:
        order=np.argsort(s['full'],kind='stable');i,j=order[:2];s['pair']=[int(i),int(j)];s['pair_x']=s['x'][j]-s['x'][i];s['allowed']=s['eligible'] and np.sum(s['full']==s['full'].min())==1;s['informative']=s['allowed'] and s['labels'][i]!=s['labels'][j];s['baseline']=outcome(s['full'],s['labels']);s['target_second']=float(s['labels'][j])
    return rows


def three_costs(rows):
    for s in rows:
        s['x']=np.column_stack([(s['full']-s['full'].mean())/s['scale'],(s['head']-s['head'].mean())/s['scale'],s['x'][:,50]])
    return rows


def objective(w,x,y,penalty):
    logits=x@w
    return float(np.mean(np.logaddexp(0,logits)-y*logits)+.5*penalty*(w@w)),x.T@(expit(logits)-y)/len(y)+penalty*w


def fit(rows,ids,penalty):
    valid=[i for i in ids if rows[i]['informative']];assert valid
    x=np.array([rows[i]['pair_x'] for i in valid]);y=np.array([rows[i]['target_second'] for i in valid]);rms=np.sqrt(np.mean(x*x,axis=0));rms[rms==0]=1;x=np.column_stack([x/rms,np.ones(len(x))]);w=np.zeros(x.shape[1]);info={'informative_scenes':len(valid),'second_wins':int(y.sum())}
    if penalty!='zero':
        r=minimize(objective,w,args=(x,y,float(penalty)),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10,'gtol':1e-6})
        if not r.success:raise RuntimeError(r.message)
        w=r.x;info['iterations']=int(r.nit)
    return dict(weights=w.tolist(),rms=rms.tolist(),penalty=penalty,fit=info)


def predict(rows,ids,model):
    w=np.array(model['weights']);logits=np.array([s['pair_x']/np.array(model['rms'])@w[:-1]+w[-1] for s in [rows[i] for i in ids]])
    values=np.array([float(rows[i]['labels'][rows[i]['pair'][1]]) if rows[i]['allowed'] and v>0 else rows[i]['baseline'] for i,v in zip(ids,logits)])
    return logits,values


def cv(rows,ids,assignment,grid):
    values=np.zeros((len(ids),len(grid)))
    for f in sorted(set(assignment)):
        train=ids[assignment!=f];test=ids[assignment==f]
        assert set(rows[i]['episode'] for i in train).isdisjoint(rows[i]['episode'] for i in test)
        for j,p in enumerate(grid):values[assignment==f,j]=predict(rows,test,fit(rows,train,p))[1]
    return values.mean(0)


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('mode',choices=['fit','apply'])
    for k in ['run','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--identity-root',type=Path);ap.add_argument('--frozen',type=Path);a=ap.parse_args();c=json.loads(a.protocol.read_text());ph=hashlib.sha256(a.protocol.read_bytes()).hexdigest();a.output.mkdir(exist_ok=False,parents=True);models={};results={};inputs={}
    frozen=json.loads(a.frozen.read_text()) if a.mode=='apply' else None
    if frozen:assert frozen['protocol_sha256']==ph
    for h in c['heads']:
        lowdim=c.get('feature_mode')=='three_costs'
        rows=load(a.run/'cost-maps','dev' if a.mode=='fit' else 'other',h,a.identity_root,'local' if lowdim else 'local_plus_channels',a.run/'channels')
        rows=prepare(three_costs(rows) if lowdim else rows);ids=np.arange(len(rows));b=np.array([s['baseline'] for s in rows]);details=[]
        inputs[h]=[dict(scene=s['scene'],hashes=s['input_hashes']) for s in rows]
        if a.mode=='fit':
            assert a.identity_root;outer=folds(rows,ids,5,c['outer_seed']);logits=np.zeros(len(ids));v=np.zeros(len(ids))
            for f in range(5):
                train=ids[outer!=f];test=ids[outer==f];scores=cv(rows,train,folds(rows,train,3,c['inner_seed_base']+f),c['grid']);p=c['grid'][int(np.argmax(scores))];m=fit(rows,train,p);logits[outer==f],v[outer==f]=predict(rows,test,m);details.append(dict(fold=f,selected=p,fit=m['fit'],scores=scores.tolist()))
            scores=cv(rows,ids,outer,c['grid']);p=c['grid'][int(np.argmax(scores))];models[h]=fit(rows,ids,p);results[h]=dict(selected=p,fit=models[h]['fit'],outer_fits=details,final_cv=scores.tolist())
        else:logits,v=predict(rows,ids,frozen['models'][h]);results[h]={}
        ix=np.random.default_rng(c['bootstrap_seed']).integers(0,len(ids),(c['bootstrap'],len(ids)));results[h].update(baseline=float(b.sum()),performance=effects(v,b,ix),switches=int(sum(s['allowed'] and t>0 for s,t in zip(rows,logits))));np.savez_compressed(a.output/(h+'-choices.npz'),scene=[s['scene'] for s in rows],logits=logits,success=v,baseline=b,pairs=[s['pair'] for s in rows],allowed=[s['allowed'] for s in rows])
        if c.get('reference'):
            fixed=np.array([float(s['labels'][s['pair'][1]]) if s['allowed'] else s['baseline'] for s in rows]);results[h]['fixed_second']=effects(fixed,b,ix)
    provenance=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=ph,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),inputs=inputs,numpy_version=np.__version__)
    if a.mode=='fit':(a.output/'frozen-model.json').write_text(json.dumps(dict(provenance,models=models),indent=2))
    else:provenance['frozen_sha256']=hashlib.sha256(a.frozen.read_bytes()).hexdigest()
    (a.output/'result.json').write_text(json.dumps(dict(provenance,completed=True,heads=results),indent=2));print(json.dumps(results,indent=2))


if __name__=='__main__':main()
