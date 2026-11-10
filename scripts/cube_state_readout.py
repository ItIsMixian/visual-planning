"""Linear physical-state readout diagnostics on paired real/predicted latents."""
import argparse,hashlib,json,datetime,subprocess
from pathlib import Path
import numpy as np
from scipy.linalg import eigh


def pool(features,grid):
    if features.ndim!=4 or features.shape[1:]!=(16,16,384) or grid not in (1,2):raise ValueError('Unexpected feature layout')
    n=len(features);width=16//grid
    return features.astype(np.float64).reshape(n,grid,width,grid,width,384).mean((2,4)).reshape(n,-1).astype(np.float32)


def fold_ids(episodes,k,seed):
    unique=np.array(sorted(set(episodes)));np.random.default_rng(seed).shuffle(unique);mapping={ep:i%k for i,ep in enumerate(unique)}
    return np.array([mapping[ep] for ep in episodes])


def ridge_family(x,y,penalties):
    mean=x.mean(0);z=x-mean;scale=np.sqrt(np.mean(z*z,0));scale[scale<1e-12]=1;z=z/scale;ym=y.mean(0);centered=y-ym
    eig,vec=eigh(z.T@z/len(z),check_finite=False);eig=np.maximum(eig,0);rhs=vec.T@(z.T@centered/len(z))
    return [dict(mean=mean,scale=scale,ymean=ym,weights=vec@(rhs/(eig[:,None]+p)),penalty=p) for p in penalties]


def predict(x,m):return (x-m['mean'])/m['scale']@m['weights']+m['ymean']


def load(root,feature):
    arrays={k:[] for k in ['E','P','xyz','initial_xyz']};ids=[];episodes=[];hashes={}
    for folder in sorted(root.glob('scene-*')):
        meta=json.loads((folder/'identity.json').read_text());f=folder/'paired.npz';h=hashlib.sha256(f.read_bytes()).hexdigest();assert h==meta['paired_sha256'];hashes[folder.name]=h;ids.append(meta['scene']);episodes.append(meta['original_episode'])
        with np.load(f,allow_pickle=False) as z:
            for k in arrays:arrays[k].append(z[k+'_'+feature].copy() if k in ['E','P'] else z[k].copy())
    assert len(ids)==193 and len(set(episodes))==193
    result={k:np.stack(v).astype(np.float64) for k,v in arrays.items()};assert result['xyz'].shape==(193,62,3)
    assert all(np.isfinite(v).all() for v in result.values())
    return result,np.array(ids),np.array(episodes),hashes


def metrics(pred,target,ix):
    difference=pred-target;err=np.linalg.norm(difference,axis=-1);scene=err.mean(1)
    centered=(pred-pred.mean(1,keepdims=True))-(target-target.mean(1,keepdims=True))
    return dict(mean_position_error_m=float(scene.mean()),ci95_m=np.quantile(scene[ix].mean(1),[.025,.975]).tolist(),axis_mae_m=np.abs(difference).mean((0,1)).tolist(),fraction_within_4cm=float((err<=.04).mean()),within_scene_centered_error_m=float(np.linalg.norm(centered,axis=-1).mean()),scene_mean_error_m=scene.tolist())


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['data','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();cfg=json.loads(a.protocol.read_text());a.output.mkdir(exist_ok=False,parents=True);results={};fit_source=cfg.get('fit_source','E');assert fit_source in ('E','P')
    for feature in cfg.get('feature_list', ['spatial2','global']):
        d,ids,episodes,hashes=load(a.data,feature)
        if cfg.get('target_mode','absolute')=='within_scene_centered':
            d={k:v-v.mean(1,keepdims=True) for k,v in d.items()}
        outer=fold_ids(episodes,5,20261109);penalties=cfg['ridge_grid'];preds={k:np.zeros_like(d['xyz']) for k in ['E','P','mean']};fits=[]
        for f in range(5):
            train=np.flatnonzero(outer!=f);test=np.flatnonzero(outer==f);assert set(episodes[train]).isdisjoint(episodes[test]);inner=fold_ids(episodes[train],3,20261110+f);loss=np.zeros((len(train),len(penalties)))
            for g in range(3):
                ti=train[inner!=g];vi=train[inner==g];models=ridge_family(d[fit_source][ti].reshape(-1,d[fit_source].shape[-1]),d['xyz'][ti].reshape(-1,3),penalties)
                for j,m in enumerate(models):loss[inner==g,j]=np.square(predict(d[fit_source][vi],m)-d['xyz'][vi]).mean((1,2))
            best=int(np.argmin(loss.mean(0)));m=ridge_family(d[fit_source][train].reshape(-1,d[fit_source].shape[-1]),d['xyz'][train].reshape(-1,3),[penalties[best]])[0]
            preds['E'][test]=predict(d['E'][test],m);preds['P'][test]=predict(d['P'][test],m);preds['mean'][test]=m['ymean'];fits.append(dict(fold=f,selected_lambda=penalties[best],validation_mse=loss.mean(0).tolist(),train_episodes=len(train),test_episodes=len(test)))
            np.savez_compressed(a.output/f'{feature}-fold-{f}.npz',**m,train_episode=episodes[train],test_episode=episodes[test]);print(feature,'fold',f,'complete',flush=True)
        preds['persistence']=d['initial_xyz'];ix=np.random.default_rng(cfg['bootstrap_seed']).integers(0,len(ids),(cfg['bootstrap'],len(ids)));summary={k:metrics(v,d['xyz'],ix) for k,v in preds.items()};delta=np.array(summary['P']['scene_mean_error_m'])-summary['E']['scene_mean_error_m']
        results[feature]=dict(metrics=summary,P_minus_E_error_m=float(delta.mean()),P_minus_E_ci95_m=np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),folds=fits,input_hashes=hashes)
        np.savez_compressed(a.output/(feature+'-predictions.npz'),scene=ids,episode=episodes,fold=outer,target=d['xyz'],**preds)
    result=dict(completed=True,fit_source=fit_source,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),git_status=subprocess.check_output(['git','status','--porcelain'],text=True),numpy_version=np.__version__,features=results)
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print('READOUT COMPLETE',flush=True)


if __name__=='__main__':main()
