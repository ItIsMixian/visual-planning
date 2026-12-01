from pathlib import Path
import json,os,subprocess
p=Path(__file__).resolve().parent
env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_','SRUN_'))}
env.update(CUDA_VISIBLE_DEVICES='',TD_OUTPUT=str(p),TD_CACHE=str(p.parent/'pusht-temporal-distance-v2-002'))
cmd=['sbatch','--parsable','--export=ALL','--no-requeue','--partition=n2c48m24','--account='+os.environ['VP_SLURM_ACCOUNT'],'--cpus-per-task=4','--mem=16G','--time=08:00:00','--job-name=td-v3','--chdir='+str(p),'--output='+str(p/'cpu-%j.log'),'--wrap','set -eu; ../../.venv-replay/bin/python -u v2_head.py && ../../.venv-replay/bin/python report.py']
(p/'submit.lock').touch(exist_ok=False)
job=subprocess.check_output(cmd,env=env,text=True).strip()
assert job.isdecimal()
(p/'submission.json').write_text(json.dumps(dict(job=job,command=cmd),indent=2))
print('TD_V3_JOB',job,flush=True)
