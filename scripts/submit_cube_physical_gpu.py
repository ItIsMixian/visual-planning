"""CPU-side cache gate followed by a single budgeted Slurm GPU submission."""
import argparse
import datetime
import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','release','cache','output']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--container-launcher',type=Path,required=True)
    a=ap.parse_args();receipt=a.release/'submitted.json';assert not receipt.exists()
    for name in ['cpu-preflight.json','container-cpu-preflight.json']:assert json.loads((a.release/name).read_text())['passed']
    split=json.loads((a.release/'split.json').read_text());ids=sorted(split['train_scene_ids']+split['evaluation_scene_ids']);assert len(ids)==193
    ph=sha(a.release/'protocol.json');deadline=time.monotonic()+5400
    while True:
        workers=[a.cache/f'identity-worker-{i}.json' for i in range(3)]
        try:ready=all(p.exists() and json.loads(p.read_text()).get('complete') for p in workers)
        except json.JSONDecodeError:ready=False
        if ready:break
        assert time.monotonic()<deadline,'CPU cache gate timed out; GPU not submitted'
        time.sleep(10)
    for p in workers:assert json.loads(p.read_text())['protocol_sha256']==ph
    for sid in ids:
        folder=a.cache/f'scene-{sid:03d}';m=json.loads((folder/'identity.json').read_text());assert m['protocol_sha256']==ph
        assert all(sha(folder/name)==h for name,h in m['file_hashes'].items())
    (a.cache/'identity.json').write_text(json.dumps({'complete':True,'scenes':ids,'protocol_sha256':ph,'device':'cpu','all_scene_hashes_verified':True},indent=2))
    hashes=json.loads((a.release/'hashes.json').read_text())
    for name,h in hashes.items():assert sha(a.release/name)==h,name
    ledger=a.release/'gpu-ledger.json';assert not ledger.exists()
    ledger.write_text(json.dumps({'authorized_gpu_hours':6,'reserved_gpu_hours':5.5,'spent_gpu_hours':0,'status':'submitting','gpu_count':1},indent=2))
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_','SRUN_')) and k not in ['CUDA_VISIBLE_DEVICES','PYTHONPATH','PYTHONHOME']}
    env.update(TZ='UTC',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    cmd=[str(a.root/'.venv-replay/bin/python'),'-u',str(a.release/'launch_cube_physical_container.py'),'--root',str(a.root),'--run',str(a.release),'--cache',str(a.cache),'--output',str(a.output),'--container-launcher',str(a.container_launcher)]
    args=['sbatch','--parsable','--requeue','--export=ALL','--account='+os.environ['VP_SLURM_ACCOUNT'],'--partition=c12m85-a100-1','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time=05:30:00','--job-name=cube-physical-001','--output='+str(a.release/'gpu-%j.log'),'--wrap',shlex.join(cmd)]
    job=subprocess.check_output(args,text=True,env=env).strip().split(';')[0]
    record={'job':job,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'command':args,'gpu_count':1,'reserved_gpu_hours':5.5,'max_total_authorized_gpu_hours':6,'protocol_sha256':ph}
    receipt.write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)


if __name__=='__main__':main()
