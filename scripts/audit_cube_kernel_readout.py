"""Reconstruct saved nonlinear predictions and compare paired episode errors."""
import argparse
import json
from pathlib import Path
import numpy as np
from cube_state_readout import load


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--pattern',default='kernel-*')
    a=ap.parse_args();assert not a.output.exists()
    results={};errors={};squared={};identities=None
    ix=np.random.default_rng(20261111).integers(0,193,(10000,193))
    for fit in sorted(a.run.glob(a.pattern)):
        if not (fit/'result.json').exists():continue
        result=json.loads((fit/'result.json').read_text())
        d,ids,episodes,_=load(a.data,result['feature']);x=d[result['domain']]
        with np.load(fit/'predictions.npz') as z:
            y=z['target'].copy();pred=z['prediction'].copy();fold=z['fold'].copy()
            np.testing.assert_array_equal(z['scene'],ids);np.testing.assert_array_equal(z['episode'],episodes)
        if identities is None:identities=(ids,episodes,fold,y)
        else:
            for first,second in zip(identities,(ids,episodes,fold,y)):np.testing.assert_array_equal(first,second)
        np.testing.assert_allclose(y,d['xyz']-d['xyz'].mean(1,keepdims=True),atol=1e-14)
        for f in range(5):
            test=fold==f
            with np.load(fit/f'fold-{f}.npz') as m:
                assert set(m['train_episode']).isdisjoint(m['test_episode'])
                assert set(m['test_episode'])==set(episodes[test])
                np.testing.assert_allclose(x[~test].reshape(-1,x.shape[-1]).mean(0),m['input_mean'],atol=1e-12,rtol=0)
                flat=(x[test].reshape(-1,x.shape[-1])-m['input_mean'])/m['input_scale'];centers=m['landmarks']
                dist=(flat*flat).sum(1)[:,None]+(centers*centers).sum(1)[None,:]-2*flat@centers.T
                phi=np.exp(-float(m['gamma'])*np.maximum(dist,0))@m['kernel_normalization'].T
                phi=phi.reshape(test.sum(),62,-1)
                if result.get('include_linear', False):
                    phi=np.concatenate([flat.reshape(test.sum(),62,-1),phi],axis=-1)
                phi-=phi.mean(1,keepdims=True)
                reconstructed=(phi-m['mean'])/m['scale']@m['weights']+m['ymean'];reconstructed-=reconstructed.mean(1,keepdims=True)
                np.testing.assert_allclose(reconstructed,pred[test],atol=1e-7,rtol=1e-6)
        err=np.linalg.norm(pred-y,axis=-1).mean(1);sq=np.square(pred-y).sum(-1).mean(1)
        errors[fit.name]=err;squared[fit.name]=sq
        np.testing.assert_allclose(err,result['metrics']['scene_mean_error_m'],atol=1e-14)
        results[fit.name]={'mean_error_m':float(err.mean()),'ci95_m':np.quantile(err[ix].mean(1),[.025,.975]).tolist(),'mse_m2':float(sq.mean()),'decisions':[{k:v for k,v in row.items() if k!='validation_mse'} for row in result['decisions']],'reconstruction_passed':True}
    assert results
    y=identities[3];errors['zero']=np.linalg.norm(y,axis=-1).mean(1);squared['zero']=np.square(y).sum(-1).mean(1)
    contrasts={}
    pairs=[(name,'zero') for name in results]
    for domain in ['E','P']:
        if f'proj16-{domain}' in errors and f'proj2-{domain}' in errors:pairs.append((f'proj16-{domain}',f'proj2-{domain}'))
    for first,second in pairs:
        delta=errors[first]-errors[second];ds=squared[first]-squared[second]
        contrasts[first+'-minus-'+second]={'difference_m':float(delta.mean()),'ci95_m':np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),'mse_difference_m2':float(ds.mean()),'mse_ci95_m2':np.quantile(ds[ix].mean(1),[.025,.975]).tolist(),'better_scenes':int((delta<0).sum()),'worse_scenes':int((delta>0).sum())}
    a.output.write_text(json.dumps({'passed':True,'results':results,'contrasts':contrasts},indent=2))


if __name__=='__main__':main()
