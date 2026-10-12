"""Post-hoc exact linear-proprio score decomposition on the frozen real-future bank."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ['root','release','bank','summary','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.release/'scripts'));os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    from cjepa_model_adapter import load_cjepa
    torch.set_num_threads(4)
    model=load_cjepa(a.root,lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2)))
    from src.custom_codes.hungarian import hungarian_cost
    encoder=model.proprio_encoder.patch_embed
    assert encoder.kernel_size==(1,) and encoder.stride==(1,)
    W=encoder.weight.detach().numpy()[:,:,0].astype(np.float64)
    b=encoder.bias.detach().numpy().astype(np.float64)
    assert W.shape[1]==4
    matrices=W.T@W/W.shape[0]
    records=[];summary=json.loads(a.summary.read_text());lookup={r['scene']:r for r in summary['rows']}
    normfiles=list(a.bank.glob('node-*/worker-*/normalization.json'));normalizers=[json.loads(p.read_text()) for p in normfiles]
    assert normalizers and all(x==normalizers[0] for x in normalizers)
    norm=normalizers[0];mean=np.array(norm['proprio_mean']);scale=np.array(norm['proprio_scale'])
    np.savez_compressed(a.output/'proprio_metric.npz',W=W,bias=b,Q=matrices,mean=mean,scale=scale)
    max_error=0.;goal_error=0.
    for path in sorted(a.bank.glob('node-*/worker-*/scene-*/result.json')):
        r=json.loads(path.read_text());assert r['completed']
        with np.load(path.parent/'features.npz') as z:
            physical=z['states'][:,-1];goal_state=z['goal_state'];emb=z['E'][:,-1];goal=z['goal'];total=z['E_cost'][:,-1]
        raw=np.concatenate([physical[:,:2],physical[:,5:7]],axis=-1)
        raw_goal=np.concatenate([goal_state[:2],goal_state[5:7]])
        x=((raw-mean)/scale).astype(np.float32).astype(np.float64)
        g=((raw_goal-mean)/scale).astype(np.float32).astype(np.float64)
        delta=x-g
        pos=np.einsum('ni,ij,nj->n',delta[:,:2],matrices[:2,:2],delta[:,:2])
        vel=np.einsum('ni,ij,nj->n',delta[:,2:],matrices[2:,2:],delta[:,2:])
        cross=2*np.einsum('ni,ij,nj->n',delta[:,:2],matrices[:2,2:],delta[:,2:])
        stored=np.square(emb[:,-1].astype(np.float64)-goal[-1].astype(np.float64)).mean(-1)
        max_error=max(max_error,float(abs(pos+vel+cross-stored).max()))
        goal_error=max(goal_error,float(abs(W@g+b-goal[-1]).max()))
        np.testing.assert_allclose(pos+vel+cross,stored,rtol=2e-5,atol=2e-6)
        np.testing.assert_allclose(W@g+b,goal[-1],rtol=2e-5,atol=2e-6)
        with torch.inference_mode():
            zv=torch.from_numpy(emb[:,:-1])[None]
            gv=torch.from_numpy(goal[:-1])[None,None].expand(1,len(emb),-1,-1)
            visual=hungarian_cost(zv,gv,cost_type='mse',pixels_dim=None)[0].numpy().astype(np.float64)
        np.testing.assert_allclose(visual+stored,total,rtol=2e-5,atol=2e-6)
        scores={'full':total,'visual_only':visual,'visual_plus_position':visual+pos,'visual_plus_velocity':visual+vel}
        success=np.array([m[-1]['success'] for m in r['physical']],bool)
        choices={k:int(v.argmin()) for k,v in scores.items()}
        assert choices['full']==r['selected']['E']
        records.append(dict(scene=r['scene'],selected=choices,success={k:bool(success[i]) for k,i in choices.items()},
            native_choice_terms={k:float(v[choices['full']]) for k,v in [('visual',visual),('position',pos),('velocity',vel),('cross',cross)]},
            native_choice_errors=r['physical'][choices['full']][-1]))
    assert len(records)==summary['scenes']
    n=len(records);draws=np.random.default_rng(42).integers(0,n,(10000,n));results={}
    for key in ['full','visual_only','visual_plus_position','visual_plus_velocity']:
        v=np.array([r['success'][key] for r in records]);base=np.array([r['success']['full'] for r in records]);diff=v.astype(int)-base.astype(int)
        results[key]=dict(count=int(v.sum()),repaired=[r['scene'] for r in records if not r['success']['full'] and r['success'][key]],
            harmed=[r['scene'] for r in records if r['success']['full'] and not r['success'][key]],
            paired_difference=float(diff.mean()),paired_ci95=np.quantile(diff[draws].mean(1),[.025,.975]).tolist())
    output=dict(completed=True,exploratory=True,scenes=n,results=results,max_decomposition_error=max_error,max_goal_reconstruction_error=goal_error,
        scope='E score only. Model weights, predictor inputs, candidates and physical outcomes fixed. Zeroing velocity score also removes position-velocity cross term. This is not a deployable P-planner improvement.',rows=records)
    (a.output/'result.json').write_text(json.dumps(output,indent=2));print(json.dumps({k:v for k,v in output.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
