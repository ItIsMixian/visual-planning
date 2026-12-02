import shlex
from pathlib import Path
import subprocess,sys,json,os
p=Path(__file__).resolve().parent
assert not json.loads((p/'baseline.json').read_text())['stop']
assert (p.parent/'data/actual.sha').read_text().split()[0]=='0dae246297a8250f22f82a5fd6ca154790bde34569f8b1f787e6332ed54f9781'
assert (p.parent/'data/maze.h5').stat().st_size==54919752616
# Actual previous single-A100 allocation 248s; reserve 1h for a single encoding attempt.
env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_','SRUN_')) and k!='CUDA_VISIBLE_DEVICES'}
def submit(label,args):
    f=p/(label+'.job')
    if f.exists():return f.read_text().strip()
    (p/(label+'.lock')).touch(exist_ok=False)
    cmd=['sbatch','--parsable','--account='+os.environ['VP_SLURM_ACCOUNT'],'--no-requeue','--export=ALL','--chdir='+str(p),'--output='+str(p/(label+'-%j.log')),'--job-name='+label,*args]
    job=subprocess.check_output(cmd,env=env,text=True).strip();assert job.isdecimal()
    f.write_text(job);print(label,job,flush=True);return job
gp=p.parents[2]/'.venv-pusht-eight-001/bin/python'
cp=p.parents[2]/'.venv-replay/bin/python'
j=submit('fine-encode',['--partition=c12m85-a100-1','--gres=gpu:1','--time=01:00:00','--cpus-per-task=8','--mem=32G','--wrap',f'NVIDIA_TF32_OVERRIDE=0 {shlex.quote(os.environ["VP_PYTORCH_LAUNCHER"])} {gp} -u maze_head.py encode --data ../data/maze.h5'])
fit=submit('fine-fit',['--partition=n2c48m24','--dependency=afterok:'+j,'--kill-on-invalid-dep=yes','--time=04:00:00','--mem=20G','--cpus-per-task=4','--wrap',f'CUDA_VISIBLE_DEVICES= {cp} -u train_heads.py'])
submit('fine-receipt',['--partition=n2c48m24','--dependency=afterany:'+j,'--time=00:05:00','--mem=1G','--cpus-per-task=1','--wrap',f'sacct -D -S 2026-12-01 -nP -j {j} -o JobID,State,Start,End,ElapsedRaw,NodeList,ExitCode,AllocTRES > gpu-ledger.txt'])
