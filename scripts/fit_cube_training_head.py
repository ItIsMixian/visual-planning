"""Fit and freeze an auxiliary physical readout using adaptation training episodes only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from cube_state_readout import fold_ids,ridge_family,predict


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['data','run']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();split=json.loads((a.run/'split.json').read_text());cfg=json.loads((a.run/'protocol.json').read_text());out=a.run/'training-head';out.mkdir(exist_ok=False)
    x=[];y=[];episodes=[];hashes={}
    for sid in split['train_scene_ids']:
        folder=a.data/f'scene-{sid:03d}';meta=json.loads((folder/'identity.json').read_text());assert meta['original_episode'] in split['train_episode_ids'];assert meta['original_episode'] not in split['evaluation_episode_ids']
        h=hashlib.sha256((folder/'paired.npz').read_bytes()).hexdigest();assert h==meta['paired_sha256'];hashes[str(sid)]=h
        with np.load(folder/'paired.npz') as z:x.append(z['E'].astype(np.float64));y.append(z['xyz'].astype(np.float64))
        episodes.append(meta['original_episode'])
    x=np.stack(x);y=np.stack(y);x-=x.mean(1,keepdims=True);y-=y.mean(1,keepdims=True)
    assert x.shape==(116,62,5,1536) and y.shape==(116,62,5,3)
    folds=fold_ids(episodes,3,20261112);penalties=cfg['ridge_grid'];loss=np.zeros((116,len(penalties)));oof=np.zeros((len(penalties),*y.shape))
    for f in range(3):
        train=folds!=f;test=~train;models=ridge_family(x[train].reshape(-1,1536),y[train].reshape(-1,3),penalties)
        for k,m in enumerate(models):
            oof[k,test]=predict(x[test],m);loss[test,k]=np.square(oof[k,test]-y[test]).mean((1,2,3))
        print('HEAD CV FOLD',f,'COMPLETE',flush=True)
    best=int(np.argmin(loss.mean(0)));baseline=float(np.square(y).mean());selected=float(loss.mean(0)[best]);assert selected<baseline,'Training-only head did not beat zero-change MSE'
    model=ridge_family(x.reshape(-1,1536),y.reshape(-1,3),[penalties[best]])[0]
    np.savez_compressed(out/'readout.npz',**model)
    np.savez_compressed(out/'oof.npz',prediction=oof[best],target=y,episode=episodes,fold=folds)
    result={'completed':True,'evaluation_episodes_accessed':False,'train_episode_count':len(episodes),'lambda':penalties[best],'cv_mse':selected,'zero_mse':baseline,'cv_mse_skill':1-selected/baseline,'all_lambda_mse':loss.mean(0).tolist(),'input_hashes':hashes,'readout_sha256':hashlib.sha256((out/'readout.npz').read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((a.run/'protocol.json').read_bytes()).hexdigest()}
    (out/'result.json').write_text(json.dumps(result,indent=2));print('HEAD COMPLETE',selected,baseline,flush=True)


if __name__=='__main__':main()
