"""Single-GPU Slurm workflow with persistent requeue budget and resumable stages."""
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path


def write_json(path,value):
    temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex);temp.write_text(json.dumps(value,indent=2));os.replace(temp,path)


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','run','cache','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    job=os.environ['SLURM_JOB_ID'];restart=int(os.environ.get('SLURM_RESTART_COUNT','0'))
    assert json.loads((a.run/'cpu-preflight.json').read_text())['passed']
    assert json.loads((a.run/'container-cpu-preflight.json').read_text())['passed']
    assert json.loads((a.cache/'identity.json').read_text())['complete']
    if (a.output/'failure.json').exists():return
    if (a.output/'completed.json').exists():return
    job_info=os.environ['CUBE_SLURM_JOB_INFO']
    start=re.search(r'\bStartTime=(\S+)',job_info).group(1)
    allocation_start=datetime.datetime.fromisoformat(start).replace(tzinfo=datetime.timezone.utc).timestamp()
    budget_file=a.output/'budget-window.json'
    if budget_file.exists():budget=json.loads(budget_file.read_text())
    else:
        budget={'first_allocation_start':allocation_start,'deadline':allocation_start+330*60,'gpu_count':1,'authorized_gpu_hours':6,'conservative_wall_window_hours':5.5,'note':'Requeue gaps count against this window; do not reset on restart.'};write_json(budget_file,budget)
    deadline=budget['deadline'];remaining=int((deadline-time.time())//60)
    attempt=a.output/('attempt-'+uuid.uuid4().hex);attempt.mkdir()
    write_json(attempt/'allocation.json',{'job':job,'restart':restart,'allocation_start':allocation_start,'start_observed':time.time(),'job_info':job_info,'remaining_minutes':remaining})
    if remaining<20 or restart>2:
        write_json(a.output/'budget-stop.json',{'job':job,'restart':restart,'remaining_minutes':remaining});return
    limit=max(1,int((deadline-allocation_start)//60))
    write_json(attempt/'time-limit-update.json',json.loads(os.environ['CUBE_LIMIT_UPDATE_RESULT']))
    scripts=Path(__file__).parent
    def stage(name,args):
        assert time.time()<deadline-60
        with (attempt/(name+'.log')).open('x') as log:
            subprocess.run([sys.executable,'-u',str(scripts/name)]+list(map(str,args)),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(1,deadline-time.time()-30))
    try:
        if not (a.output/'gpu-gate.json').exists():
            stage('gate_cube_gpu_baseline.py',['--root',a.root,'--run',a.run,'--cache',a.cache,'--output',a.output/'gpu-gate.json'])
        stage('train_cube_physical_supervision.py',['--root',a.root,'--run',a.run,'--cache',a.cache,'--output',a.output/'training','--deadline',deadline])
        stage('evaluate_cube_physical_supervision.py',['--root',a.root,'--run',a.run,'--cache',a.cache,'--training',a.output/'training','--output',a.output/'evaluation','--deadline',deadline])
        summary=json.loads((a.output/'evaluation/summary.json').read_text());assert summary['completed']
        archive=Path.home()/(a.output.name+'-evidence.zip')
        if archive.exists():
            with zipfile.ZipFile(archive) as z:
                assert z.testzip() is None
                assert z.read('evaluation/summary.json')==(a.output/'evaluation/summary.json').read_bytes()
        else:
            temp=archive.with_name(archive.name+'.tmp-'+uuid.uuid4().hex)
            with zipfile.ZipFile(temp,'x',zipfile.ZIP_DEFLATED) as z:
                for p in a.output.rglob('*'):
                    if p.is_file() and p.suffix in ['.json','.jsonl','.npz','.log']:z.write(p,str(p.relative_to(a.output)))
                for p in a.run.rglob('*'):
                    if p.is_file() and p.suffix in ['.json','.py','.npz']:z.write(p,'release/'+str(p.relative_to(a.run)))
            os.replace(temp,archive)
        selected=json.loads((a.output/'training/selection.json').read_text())['checkpoint']
        weights={arm:{'path':str(a.output/'training'/arm/selected),'sha256':hashlib.sha256((a.output/'training'/arm/selected).read_bytes()).hexdigest()} for arm in ['control','physical']}
        write_json(a.output/'completed.json',{'completed':True,'job':job,'finished':time.time(),'gpu_wall_upper_bound_hours':(time.time()-budget['first_allocation_start'])/3600,'evidence_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'weights':weights})
        print('GPU EXPERIMENT COMPLETE',flush=True)
    except Exception as error:
        write_json(a.output/'failure.json',{'job':job,'restart':restart,'error':repr(error),'time':time.time()});raise


if __name__=='__main__':main()
