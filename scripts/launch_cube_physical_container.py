"""Host-side Slurm accounting guard before entering the read-only CUDA image."""
import argparse
import datetime
import json
import os
import re
import subprocess
import time
from pathlib import Path
from run_cube_physical_gpu_job import write_json


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','run','cache','output']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--container-launcher',type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(exist_ok=True,parents=True);job=os.environ['SLURM_JOB_ID'];restart=int(os.environ.get('SLURM_RESTART_COUNT','0'))
    if any((a.output/n).exists() for n in ['completed.json','failure.json']):return
    info=subprocess.check_output(['scontrol','show','job',job,'-o'],text=True)
    started=datetime.datetime.fromisoformat(re.search(r'\bStartTime=(\S+)',info).group(1)).replace(tzinfo=datetime.timezone.utc).timestamp()
    path=a.output/'budget-window.json'
    if not path.exists():write_json(path,{'first_allocation_start':started,'deadline':started+330*60,'gpu_count':1,'authorized_gpu_hours':6,'conservative_wall_window_hours':5.5,'note':'Requeue gaps conservatively consume the same absolute window.'})
    budget=json.loads(path.read_text());remaining=int((budget['deadline']-time.time())//60)
    if remaining<20 or restart>2:
        write_json(a.output/'budget-stop.json',{'job':job,'restart':restart,'remaining_minutes':remaining});return
    limit=max(1,int((budget['deadline']-started)//60));update=subprocess.run(['scontrol','update','JobId='+job,'TimeLimit='+str(limit)],capture_output=True,text=True)
    env=dict(os.environ,CUBE_SLURM_JOB_INFO=info,CUBE_LIMIT_UPDATE_RESULT=json.dumps({'returncode':update.returncode,'stdout':update.stdout,'stderr':update.stderr,'minutes':limit}))
    cmd=[str(a.container_launcher),str(a.root/'.venv-cube-physical-cu130-001/bin/python'),'-u',str(a.run/'run_cube_physical_gpu_job.py')]
    for k in ['root','run','cache','output']:cmd+=['--'+k,str(getattr(a,k))]
    raise SystemExit(subprocess.call(cmd,env=env))


if __name__=='__main__':main()
