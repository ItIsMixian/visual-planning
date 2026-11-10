"""Independent parameter reconstruction and paired temporal curve checks."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from cube_state_readout import load,fold_ids


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['prepared','fits','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists()
    report=json.loads((a.fits/'curves.json').read_text());assert report['completed']
    checks={};identity=None
    ix=np.random.default_rng(20261111).integers(0,193,(10000,193))
    for step in [5,10,15,20,25]:
        d,ids,episodes,hashes=load(a.prepared/f'step-{step:02d}','spatial2')
        d={k:v-v.mean(1,keepdims=True) for k,v in d.items()}
        folds=fold_ids(episodes,5,20261109)
        if identity is None:identity=(ids,episodes,folds)
        else:
            for first,second in zip(identity,(ids,episodes,folds)):np.testing.assert_array_equal(first,second)
        predictions={}
        for domain in ['E','P']:
            folder=a.fits/f'step-{step:02d}-{domain}'
            with np.load(folder/'spatial2-predictions.npz') as z:
                np.testing.assert_array_equal(z['fold'],folds)
                np.testing.assert_array_equal(z['target'],d['xyz'])
                saved={key:z[key].copy() for key in ['E','P']}
            for f in range(5):
                test=folds==f
                with np.load(folder/f'spatial2-fold-{f}.npz') as m:
                    assert set(m['test_episode'])==set(episodes[test])
                    assert set(m['train_episode'])==set(episodes[~test])
                    np.testing.assert_allclose(m['mean'],d[domain][~test].reshape(-1,1536).mean(0),atol=1e-12,rtol=0)
                    for key in ['E','P']:
                        rebuilt=(d[key][test]-m['mean'])/m['scale']@m['weights']+m['ymean']
                        np.testing.assert_allclose(rebuilt,saved[key][test],atol=1e-10,rtol=0)
            if domain=='E':predictions.update(EfitE=saved['E'],EfitP=saved['P'])
            else:predictions['PfitP']=saved['P']
        zero=np.sqrt(np.square(d['xyz']).sum(2)).mean(1)
        expected=report['curves'][str(step)]
        np.testing.assert_allclose(zero.mean(),expected['zero_variation_error_m'],atol=1e-14,rtol=0)
        for label,pred in predictions.items():
            err=np.sqrt(np.square(pred-d['xyz']).sum(2)).mean(1)
            np.testing.assert_allclose(err.mean(),expected[label]['mean_error_m'],atol=1e-14,rtol=0)
            np.testing.assert_allclose(np.quantile(err[ix].mean(1),[.025,.975]),expected[label]['ci95_m'],atol=1e-14,rtol=0)
            np.testing.assert_allclose(err.mean()/zero.mean(),expected[label]['relative_to_zero'],atol=1e-12,rtol=0)
        checks[step]={'reconstruction_passed':True,'source_files_verified':len(hashes),'episodes':len(set(episodes))}
    a.output.write_text(json.dumps({'passed':True,'checks':checks,'curves_sha256':hashlib.sha256((a.fits/'curves.json').read_bytes()).hexdigest()},indent=2))


if __name__=='__main__':main()
