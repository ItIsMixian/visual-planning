"""Prediction-only ridge residual calibration; fit and transfer are separate calls."""
import argparse, datetime, hashlib, json, subprocess
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from cube_token_region_scores import patch_weights
from cube_score_interventions import outcome
from analyze_cube_cost_blends import effects
from calibrate_cube_cost_ranker import folds


def features(p, box, other_box, feature_mode='local'):
    """No realized future or success label is accepted by this function."""
    w=patch_weights(box); v=patch_weights(other_box)
    head=(p*w).sum((1,2))/w.sum(); full=p.mean((1,2))
    other=(p*v).sum((1,2))/v.sum()
    cx=(box[0]+box[2])/2; cy=(box[1]+box[3])/2
    x=np.clip((cx-7)/14+np.arange(-3,4),0,15)
    y=np.clip((cy-7)/14+np.arange(-3,4),0,15)
    xx,yy=np.meshgrid(x,y); x0=xx.astype(int); y0=yy.astype(int)
    x1=np.minimum(x0+1,15); y1=np.minimum(y0+1,15)
    dx=xx-x0; dy=yy-y0
    samples=p[:,y0,x0]*(1-dx)*(1-dy)+p[:,y0,x1]*dx*(1-dy)+p[:,y1,x0]*(1-dx)*dy+p[:,y1,x1]*dx*dy
    raw=np.column_stack([samples.reshape(len(p),49),full,other])
    scale=max(float(head.std()),float(full.std()),1.)
    normalized=(raw-raw.mean(0))/scale
    if feature_mode=='local_plus_fullmap':
        flat=p.reshape(len(p),256)
        normalized=np.column_stack([normalized,(flat-flat.mean(0))/scale])
    elif feature_mode!='local':raise ValueError(feature_mode)
    return normalized,scale,head,full,w


def append_channels(x, channels, scale):
    if channels.shape!=(len(x),768) or not np.isfinite(channels).all():raise ValueError('Invalid channel features')
    return np.column_stack([x,(channels-channels.mean(0))/scale])


def load(root,cohort,head,identity=None,feature_mode='local',channel_root=None):
    rows=[]
    for folder in sorted((root/(cohort+'_P')).glob('scene-*')):
        ef=root/(cohort+'_E')/folder.name
        m=json.loads((folder/'result.json').read_text()); em=json.loads((ef/'result.json').read_text())
        assert all(m[k]==em[k] for k in ['scene','row','action_sha256','region'])
        with np.load(folder/'cost-map.npz') as p,np.load(ef/'cost-map.npz') as e:
            assert np.array_equal(p['success'],e['success'])
            labels=p['success'].copy(); full=p['cost_map'].mean((1,2)); eligible=m['region']['eligible']
            if eligible:
                key='goal_box' if head=='goal64' else 'control_box'; other='control_box' if head=='goal64' else 'goal_box'
                x,scale,h,full,w=features(p['cost_map'],m['region'][key],m['region'][other],'local' if feature_mode=='local_plus_channels' else feature_mode)
                truth=(e['cost_map']*w).sum((1,2))/w.sum(); residual=truth-h
                target=(residual-residual.mean())/scale
            else:
                x=np.zeros((62,307 if feature_mode=='local_plus_fullmap' else 51)); scale=1.; h=full.copy(); truth=full.copy(); target=np.zeros(62)
            assert np.array_equal(np.flatnonzero(full==full.min()),np.flatnonzero(p['original']==p['original'].min()))
        extra_hash=None
        if feature_mode=='local_plus_channels':
            assert channel_root is not None
            cf=channel_root/cohort/folder.name;cm=json.loads((cf/'result.json').read_text())
            assert all(cm[k]==m[k] for k in ['scene','row','action_sha256','region','source_features_sha256'])
            extra_hash=hashlib.sha256((cf/'channels.npz').read_bytes()).hexdigest();assert extra_hash==cm['channels_sha256']
            with np.load(cf/'channels.npz') as z:
                channels=z[head]
                if eligible:np.testing.assert_allclose(channels[:,384:].sum(1),h,rtol=1e-10,atol=1e-8)
                x=append_channels(x,channels,scale)
        episode=m['scene']
        if identity:
            files=list(identity.glob(f"worker-*/scene-{m['scene']:03d}/result.json")); assert len(files)==1
            ident=json.loads(files[0].read_text()); assert all(ident[k]==m[k] for k in ['row','action_sha256'])
            episode=ident['original_episode']
        rows.append(dict(scene=m['scene'],episode=episode,eligible=eligible,x=x,target=target,scale=scale,head=h,full=full,truth=truth,labels=labels,input_hashes=[hashlib.sha256((f/'cost-map.npz').read_bytes()).hexdigest() for f in [folder,ef]]+([extra_hash] if extra_hash else [])))
    assert len(rows)==(193 if cohort=='dev' else 351)
    return rows


def fit(rows,ids,penalty):
    valid=[i for i in ids if rows[i]['eligible']]
    x=np.concatenate([rows[i]['x'] for i in valid]); y=np.concatenate([rows[i]['target'] for i in valid])
    rms=np.sqrt(np.mean(x*x,axis=0)); rms[rms==0]=1
    z=x/rms
    if isinstance(penalty,dict):
        from sklearn.ensemble import ExtraTreesRegressor
        params={k:v for k,v in penalty.items() if k!='type'}
        assert penalty['type']=='extra_trees'
        estimator=ExtraTreesRegressor(**params).fit(z,y)
        return {'estimator':estimator,'rms':rms.tolist(),'penalty':penalty}
    w=np.zeros(x.shape[1]) if penalty=='zero' else np.linalg.solve(z.T@z/len(z)+float(penalty)*np.eye(z.shape[1]),z.T@y/len(z))
    return {'weights':w.tolist(),'rms':rms.tolist(),'penalty':penalty}


def predict(rows,ids,model):
    if 'estimator' in model:
        x=np.concatenate([rows[i]['x'] for i in ids])/np.array(model['rms'])
        values=model['estimator'].predict(x).reshape(len(ids),62)
        values[[not rows[i]['eligible'] for i in ids]]=0
        return values-values.mean(1,keepdims=True)
    return np.array([rows[i]['x']/np.array(model['rms'])@np.array(model['weights']) for i in ids])


def cv(rows,ids,assignment,grid):
    losses=np.zeros((len(ids),len(grid)))
    for f in sorted(set(assignment)):
        train=ids[assignment!=f]; test=ids[assignment==f]
        assert set(rows[i]['episode'] for i in train).isdisjoint(rows[i]['episode'] for i in test)
        for j,penalty in enumerate(grid):
            pred=predict(rows,test,fit(rows,train,penalty))
            losses[assignment==f,j]=np.array([np.mean((v-rows[i]['target'])**2) for i,v in zip(test,pred)])
    valid=np.array([rows[i]['eligible'] for i in ids])
    return losses[valid].mean(0)


def metrics(rows,pred,config):
    n=len(rows); ix=np.random.default_rng(config['bootstrap_seed']).integers(0,n,(config['bootstrap'],n))
    baseline=np.array([outcome(s['full'],s['labels']) for s in rows]); hb=np.array([outcome(s['head'],s['labels']) for s in rows])
    full=[]; head=[]; ranks=[]; losses=[]; zero=[]; records=[]
    for s,v in zip(rows,pred):
        correction=v*s['scale'] if s['eligible'] else np.zeros(62)
        fc=s['full']+(64/224)**2*correction; hc=s['head']+correction
        full.append(outcome(fc,s['labels'])); head.append(outcome(hc,s['labels']))
        if s['eligible']:
            losses.append(float(np.mean((v-s['target'])**2))); zero.append(float(np.mean(s['target']**2)))
            if np.std(s['truth'])>0 and np.std(hc)>0 and np.std(s['head'])>0:
                ranks.append([float(spearmanr(s['head'],s['truth']).statistic),float(spearmanr(hc,s['truth']).statistic)])
        records.append({'scene':s['scene'],'full_success':full[-1],'head_success':head[-1]})
    return {'baseline':float(baseline.sum()),'corrected_full':effects(np.array(full),baseline,ix),'head_baseline':float(hb.sum()),'corrected_head':effects(np.array(head),hb,ix),'residual_mse':float(np.mean(losses)),'zero_mse':float(np.mean(zero)),'head_rank_mean_before_after':np.mean(ranks,0).tolist(),'rank_scenes':len(ranks),'rows':records}


def main():
    ap=argparse.ArgumentParser(__doc__); ap.add_argument('mode',choices=['fit','apply'])
    for name in ['maps','output','protocol']: ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--identity-root',type=Path); ap.add_argument('--frozen',type=Path)
    ap.add_argument('--channels',type=Path)
    a=ap.parse_args(); config=json.loads(a.protocol.read_text()); a.output.mkdir(parents=True,exist_ok=False)
    frozen=json.loads(a.frozen.read_text()) if a.mode=='apply' else {}
    ph=hashlib.sha256(a.protocol.read_bytes()).hexdigest()
    if a.mode=='apply':
        assert frozen['protocol_sha256']==ph
        for model in frozen['models'].values():
            if 'estimator_file' in model:
                import joblib
                path=a.frozen.parent/model['estimator_file']
                assert hashlib.sha256(path.read_bytes()).hexdigest()==model['estimator_sha256']
                model['estimator']=joblib.load(path)
    results={}; models={}; inputs={}
    for head in config['heads']:
        rows=load(a.maps,'dev' if a.mode=='fit' else 'other',head,a.identity_root,config.get('feature_mode','local'),a.channels); ids=np.arange(len(rows))
        inputs[head]=[{'scene':s['scene'],'hashes':s['input_hashes']} for s in rows]
        if a.mode=='fit':
            assert a.identity_root
            outer=folds(rows,ids,5,config['outer_seed']); pred=np.zeros((len(rows),62)); fits=[]
            for f in range(5):
                train=ids[outer!=f]; test=ids[outer==f]
                loss=cv(rows,train,folds(rows,train,3,config['inner_seed_base']+f),config['grid'])
                selected=config['grid'][int(np.argmin(loss))]; model=fit(rows,train,selected)
                pred[outer==f]=predict(rows,test,model); fits.append({'fold':f,'selected':selected,'grid_mse':loss.tolist()})
            loss=cv(rows,ids,outer,config['grid']); selected=config['grid'][int(np.argmin(loss))]
            models[head]=fit(rows,ids,selected)
            results[head]={'nested_oof':metrics(rows,pred,config),'outer_fits':fits,'final_grid_mse':loss.tolist(),'selected':selected}
        else:
            pred=predict(rows,ids,frozen['models'][head]); results[head]=metrics(rows,pred,config)
        np.savez_compressed(a.output/(head+'-predictions.npz'),scene=[s['scene'] for s in rows],normalized_residual=pred)
    provenance={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol_sha256':ph,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),'numpy_version':np.__version__,'inputs':inputs,'missing_region_policy':'excluded from fitting and residual MSE; unchanged baseline evaluation','scope':'Exploratory; conditional cross-validation; realized costs used as targets only; no independent confirmation'}
    if a.mode=='fit':
        for head,model in models.items():
            if 'estimator' in model:
                import joblib,sklearn
                path=a.output/(head+'-estimator.joblib');joblib.dump(model.pop('estimator'),path)
                model.update(estimator_file=path.name,estimator_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),sklearn_version=sklearn.__version__)
        (a.output/'frozen-model.json').write_text(json.dumps(dict(provenance,models=models),indent=2))
    else: provenance['frozen_sha256']=hashlib.sha256(a.frozen.read_bytes()).hexdigest()
    (a.output/'result.json').write_text(json.dumps(dict(provenance,completed=True,heads=results),indent=2))
    for head,r in results.items(): print(head,json.dumps({k:v for k,v in r.items() if k not in ['rows','outer_fits']},default=str))


if __name__=='__main__': main()
