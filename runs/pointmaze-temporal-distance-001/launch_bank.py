"""Gate a single capped A100 bank job on the CPU forward/reference and replay."""
import json,os,shlex,subprocess
from pathlib import Path
import numpy as np
import torch
from model_bank import image_tensor,load_model,root
def verify(device):
    with np.load(root/'td-maze-reference.npz') as r,torch.inference_mode():
        m=load_model(device)
        x=image_tensor(r['pixels'],device)
        z=m.encode({'pixels':x[:,None]})['emb'][:,-1]
        p=m.rollout({'pixels':x[:1,None,None].expand(1,2,1,-1,-1,-1)},torch.from_numpy(r['actions']).to(device))['predicted_emb'][0,:,-1]
        err={}
        for key,value in [('z',z),('P',p)]:
            actual=value.cpu().numpy();err[key]=float(np.max(np.abs(actual-r[key])))
            np.testing.assert_allclose(actual,r[key],atol=1e-4,rtol=1e-4)
        return err
def submit(label,args,env):
    path=root/(label+'.job')
    if path.exists():return path.read_text().strip()
    (root/(label+'.lock')).touch(exist_ok=False)
    cmd=['sbatch','--parsable','--export=ALL','--no-requeue','--account='+os.environ['VP_SLURM_ACCOUNT'],'--job-name='+label,'--output='+str(root/(label+'-%j.log')),'--chdir='+str(root),*args]
    (root/(label+'-submission.json')).write_text(json.dumps(cmd,indent=2))
    job=subprocess.check_output(cmd,env=env,text=True).strip()
    assert job.isdecimal();path.write_text(job);print(label,job,flush=True);return job
if __name__=='__main__':
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_','SRUN_')) and k!='CUDA_VISIBLE_DEVICES'}
    env['LIBGL_ALWAYS_SOFTWARE']='1';env['EGL_PLATFORM']='surfaceless';env['MUJOCO_GL']='egl'
    assert (root/'smoke-receipt.json').exists()
    assert np.load(root/'smoke_replays/000.npz')['bfs'].shape==(62,)
    ref=verify('cpu')
    (root/'numerical-parity.json').write_text(json.dumps(ref))
    gpu_python=str(root.parents[2]/'.venv-pusht-eight-001/bin/python')
    replay_python=str(root.parents[2]/'.venv-replay/bin/python')
    env_python=str(root.parent/'native-cpu/env/bin/python')
    gpu=submit('maze-bank',['--partition=c12m85-a100-1','--gres=gpu:1','--cpus-per-task=6','--mem=32G','--time=01:30:00','--wrap','NVIDIA_TF32_OVERRIDE=0 '+shlex.quote(os.environ['VP_PYTORCH_LAUNCHER'])+' '+gpu_python+' -u model_bank.py bank'],env)
    cpu=submit('maze-replay',['--partition=n2c48m24','--cpus-per-task=6','--mem=20G','--time=04:00:00','--dependency=afterok:'+gpu,'--kill-on-invalid-dep=yes','--wrap','set -eu; test -s bank-receipt.json || exit 0; '+env_python+' native_bank.py --replay && '+replay_python+' model_bank.py replay_features && '+env_python+' space_check.py'],env)

