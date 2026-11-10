"""Run fixed horizon probes and summarize paired curves without onset selection."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--prepared',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    steps=[5,10,15,20,25];summaries={};scene_errors={};target_errors={}
    ix=np.random.default_rng(20261111).integers(0,193,(10000,193))
    identity=None
    for step in steps:
        preds={}
        for domain in ['E','P']:
            out=a.output/f'step-{step:02d}-{domain}'
            subprocess.run([sys.executable,str(Path(__file__).with_name('cube_state_readout.py')),'--data',str(a.prepared/f'step-{step:02d}'),'--protocol',str(a.prepared/f'protocol-{step:02d}-{domain}.json'),'--output',str(out)],check=True)
            with np.load(out/'spatial2-predictions.npz') as z:
                current=(z['scene'].copy(),z['episode'].copy(),z['fold'].copy())
                if identity is None:identity=current
                else:
                    for first,second in zip(identity,current):np.testing.assert_array_equal(first,second)
                target=z['target'].copy()
                if domain=='E':preds.update(EfitE=z['E'].copy(),EfitP=z['P'].copy())
                else:preds['PfitP']=z['P'].copy()
        target_errors[step]=np.linalg.norm(target,axis=-1).mean(1)
        zero_squared=np.square(target).sum(-1).mean(1)
        report={'zero_variation_error_m':float(target_errors[step].mean())}
        for label,pred in preds.items():
            err=np.linalg.norm(pred-target,axis=-1).mean(1);sq=np.square(pred-target).sum(-1).mean(1)
            scene_errors[step,label]=err
            report[label]={'mean_error_m':float(err.mean()),'ci95_m':np.quantile(err[ix].mean(1),[.025,.975]).tolist(),'relative_to_zero':float(err.mean()/target_errors[step].mean()),'relative_to_zero_ci95':np.quantile(err[ix].mean(1)/target_errors[step][ix].mean(1),[.025,.975]).tolist(),'mse_skill_vs_zero':float(1-sq.mean()/zero_squared.mean())}
        for label in ['EfitP','PfitP']:
            delta=scene_errors[step,label]-scene_errors[step,'EfitE']
            report[label+'_minus_EfitE']={'difference_m':float(delta.mean()),'ci95_m':np.quantile(delta[ix].mean(1),[.025,.975]).tolist()}
        summaries[step]=report
    changes={}
    for label in ['EfitE','EfitP','PfitP']:
        delta=scene_errors[25,label]-scene_errors[5,label]
        relative_samples=scene_errors[25,label][ix].mean(1)/target_errors[25][ix].mean(1)-scene_errors[5,label][ix].mean(1)/target_errors[5][ix].mean(1)
        changes[label]={'25_minus_5_m':float(delta.mean()),'ci95_m':np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),'relative_25_minus_5':summaries[25][label]['relative_to_zero']-summaries[5][label]['relative_to_zero'],'relative_ci95':np.quantile(relative_samples,[.025,.975]).tolist()}
    (a.output/'curves.json').write_text(json.dumps({'completed':True,'scenes':193,'steps':steps,'curves':summaries,'changes':changes,'interpretation':'Exploratory grouped readout curves. No posthoc onset claim; changing target dispersion, history and representation shift limit causal interpretation.'},indent=2))


if __name__=='__main__':main()
