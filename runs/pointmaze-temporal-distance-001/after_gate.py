import shlex
"""Only start the encoding and CPU fitting chain if the space and budget gates pass."""
import json,os
from pathlib import Path
from launch_bank import submit
root=Path(__file__).resolve().parent
def main():
    base=json.loads((root/'baseline.json').read_text())
    if base['stop']:
        print('STOP: frozen replay-regret or sample-count rule');return
    assert (root.parent/'data/actual.sha').read_text().split()[0]==(root/'autodl-hdf5.sha256').read_text(encoding='utf-8-sig').split()[0]
    assert (root.parent/'data/maze.h5').stat().st_size==54919752616
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_','SRUN_')) and k!='CUDA_VISIBLE_DEVICES'}
    gp=str(root.parents[2]/'.venv-pusht-eight-001/bin/python')
    cp=str(root.parents[2]/'.venv-replay/bin/python')
    # The bank reservation was capped at 90 min, so 30 min is available even
    # without taking credit for early bank completion.
    gid=submit('maze-encode',['--partition=c12m85-a100-1','--gres=gpu:1','--cpus-per-task=8','--mem=32G','--time=00:30:00','--wrap','NVIDIA_TF32_OVERRIDE=0 '+shlex.quote(os.environ['VP_PYTORCH_LAUNCHER'])+' '+gp+' -u maze_head.py encode --data ../data/maze.h5'],env)
    submit('maze-fit',['--partition=n2c48m24','--cpus-per-task=4','--mem=20G','--time=04:00:00','--dependency=afterok:'+gid,'--kill-on-invalid-dep=yes','--wrap','CUDA_VISIBLE_DEVICES= '+cp+' -u maze_head.py fit'],env)
if __name__=='__main__':main()
