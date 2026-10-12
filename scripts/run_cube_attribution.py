"""Six independent CPU shards over immutable ten-scene attribution batches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ['root','bank','output','reference']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task-index',type=int,required=True,choices=range(6))
    a=p.parse_args()
    import fcntl
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/f'shard-{a.task_index}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert int(os.environ.get('SLURM_RESTART_COUNT','0'))<=3
    digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    manifest=json.loads((a.bank/'manifest.json').read_text())
    assert manifest['scene_count']==193 and len(manifest['batches'])==20
    for index,entry in enumerate(manifest['batches']):
        if index%6!=a.task_index:continue
        bank=a.bank/entry['name'];out=a.output/entry['name']
        assert digest(bank/'config.json')==entry['config_sha256']
        assert digest(bank/'candidate_actions.npy')==entry['actions_sha256']
        result=out/'result.json'
        try: completed=result.exists() and json.loads(result.read_text()).get('completed')
        except json.JSONDecodeError:completed=False
        if completed:
            cfg=json.loads((out/'config.json').read_text())
            assert cfg['bank_sha256']==entry['actions_sha256']
            assert cfg['bank_config_sha256']==entry['config_sha256']
            for name in ['diagnose_cube_candidates.py','cube_model_adapter.py']:
                assert digest(out/name)==digest(Path(__file__).with_name(name))
            print('SKIP VERIFIED',entry['name'],flush=True);continue
        log=out.with_suffix('.log')
        if out.exists() or log.exists():
            assert not (out/'failure.json').exists(), 'Code failure requires review'
            archive=a.output/'interrupted';archive.mkdir(exist_ok=True)
            attempt=len(list(archive.glob(out.name+'-attempt-*')))+1
            assert attempt<=3
            dest=archive/f'{out.name}-attempt-{attempt}';dest.mkdir()
            for x in [out,log,dest]:assert x.resolve().is_relative_to(a.output.resolve())
            if out.exists():out.rename(dest/'partial')
            if log.exists():log.rename(dest/'output.log')
        print('START',entry['name'],flush=True)
        with log.open('x') as stream:
            subprocess.run([sys.executable,str(Path(__file__).with_name('diagnose_cube_candidates.py')),
                '--root',str(a.root),'--reference',str(a.reference),'--bank-dir',str(bank),'--output',str(out)],
                check=True,stdout=stream,stderr=subprocess.STDOUT)
        print('COMPLETE',entry['name'],flush=True)


if __name__=='__main__':main()
