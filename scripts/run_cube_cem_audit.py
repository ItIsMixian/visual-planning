"""Resumable per-scene CEM capture/replay; no completed-result overwrites."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ['root','output','protocol']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--phase',choices=['dev','full'],required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=6)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--only-scene',type=int)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.output/f'{a.phase}-{a.shard}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=json.loads(a.protocol.read_text())
    ids=protocol['dev_scene_ids'] if a.phase=='dev' else protocol['all_scene_ids']
    ids=[i for k,i in enumerate(ids) if k%a.shards==a.shard] if a.only_scene is None else [a.only_scene]
    scripts=Path(__file__).parent
    digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    code={f.name:digest(f) for f in scripts.glob('*.py')}
    def run_scene(scene):
        sceneout=a.output/f'scene-{scene:03d}';sceneout.mkdir(exist_ok=True)
        for stage in ['capture','replay']:
            completed=False
            for folder in sorted(x for x in sceneout.glob(stage+'-*') if x.is_dir()):
                result=folder/'result.json'
                if result.exists() and json.loads(result.read_text()).get('completed'):
                    meta=json.loads((folder/'runner_provenance.json').read_text())
                    assert meta['code']==code and meta['protocol_sha256']==digest(a.protocol)
                    completed=True;break
            if not completed:
                attempts=[x for x in sceneout.glob(stage+'-*') if x.is_dir()];assert len(attempts)<4
                folder=sceneout/f'{stage}-{len(attempts)+1:02d}'
                log=sceneout/f'{stage}-{len(attempts)+1:02d}.log'
                # Directories count only; interrupted logs are retained too.
                command=[sys.executable,str(scripts/('capture_cube_cem.py' if stage=='capture' else 'diagnose_cube_candidates.py')),
                    '--root',str(a.root),'--output',str(folder)]
                if stage=='capture':
                    command+=['--reference',str(a.root/'runs/cube193-bank-001'),'--scene',str(scene)]
                    if protocol.get('candidate_mode')=='final':
                        oldroot=a.root/protocol['prior_run']/f'scene-{scene:03d}'
                        prior=[x for x in oldroot.glob('capture-*') if (x/'result.json').exists()
                               and json.loads((x/'result.json').read_text()).get('completed')]
                        assert len(prior)==1
                        command+=['--candidate-mode','final','--prior-capture',str(prior[0])]
                else:
                    command+=['--reference',str(a.root/'runs/cube193-bank-001'),'--bank-dir',str(capture)]
                    if protocol.get('prediction_batch_size'):
                        command+=['--prediction-batch-size',str(protocol['prediction_batch_size'])]
                start=time.time()
                print('START',scene,stage,flush=True)
                with log.open('x') as stream:
                    try:
                        subprocess.run(command,check=True,stdout=stream,stderr=subprocess.STDOUT)
                    except BaseException as exc:
                        folder.mkdir(exist_ok=True)
                        (folder/'runner_failure.json').write_text(json.dumps(dict(error=repr(exc),code=code,
                            protocol_sha256=digest(a.protocol),job=os.environ.get('SLURM_JOB_ID')),indent=2))
                        raise
                (folder/'runner_provenance.json').write_text(json.dumps(dict(code=code,protocol_sha256=digest(a.protocol),
                    seconds=time.time()-start,job=os.environ.get('SLURM_JOB_ID')),indent=2))
                print('COMPLETE',scene,stage,time.time()-start,flush=True)
            if stage=='capture':capture=folder
        return scene
    with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(run_scene,ids))
    print('SHARD COMPLETE',a.phase,a.shard,len(ids),flush=True)

if __name__=='__main__':main()
