import shlex
from pathlib import Path
import subprocess,json,os
p=Path.cwd();formal=p.parent/'cjepa-no-proprio-formal-001'
if not os.environ.get('VP_EXPECTED_USER') or os.environ.get('USER') != os.environ['VP_EXPECTED_USER']:
    raise RuntimeError('Set VP_EXPECTED_USER to the authorized job owner')
assert (p/'weights-equivalence.txt').read_text().strip().endswith('326 29 696690')
env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_','SRUN_')) and k!='CUDA_VISIBLE_DEVICES'}
def submit(name,args):
    path=p/(name+'.job')
    if path.exists():return path.read_text().strip()
    (p/(name+'.lock')).touch(exist_ok=False)
    cmd=['sbatch','--parsable','--account='+os.environ['VP_SLURM_ACCOUNT'],'--no-requeue','--export=ALL','--chdir='+str(p),'--output='+str(p/(name+'-%j.log')),'--job-name='+name,*args]
    (p/(name+'-submit.json')).write_text(json.dumps(cmd,indent=2))
    j=subprocess.check_output(cmd,env=env,text=True).strip();assert j.isdecimal()
    path.write_text(j);print(name,j,flush=True);return j
py=str(formal/'env/bin/python')
prefix='set -eu; source '+str(formal/'formal-env.sh')+'; export PYTHONPATH="$PWD:$PYTHONPATH" NVIDIA_TF32_OVERRIDE=0; '+shlex.quote(os.environ['VP_PYTORCH_LAUNCHER'])+' '+py+' -u '
j=submit('cjA-eval',['--partition=c12m85-a100-1','--gres=gpu:1','--time=01:00:00','--cpus-per-task=8','--mem=48G','--wrap',prefix+'benchmark.py'])
submit('cjA-report',['--partition=n2c48m24','--dependency=afterany:'+j,'--time=00:30:00','--mem=12G','--cpus-per-task=4','--wrap',f'sacct -S 2026-12-01 -nP -j {j} -o JobID,State,Start,End,ElapsedRaw,ExitCode,AllocTRES > ledger.txt; if test -f endpoint-complete.json; then '+prefix+'compare_arms.py; fi; tar -czf ~/cjA-eval-final.tgz --ignore-failed-read *.json *.txt *.csv *.log *.job published-pilot/scene-*/native-cost-check.json published-remaining/scene-*/native-cost-check.json'])
