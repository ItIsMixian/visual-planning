"""Run the frozen confirmation bank, replay and teacher control per scene."""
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
    for key in ['root','prepared','protocol','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=6)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.output/f'shard-{a.shard}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sha=hashlib.sha256(a.protocol.read_bytes()).hexdigest()
    selected=json.loads((a.prepared/'selection.json').read_text());assert selected['protocol_sha256']==sha
    ids=selected['all_scene_ids'][a.shard::a.shards];scripts=Path(__file__).parent
    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts.glob('*.py')}
    def run(scene):
        directory=a.output/f'scene-{scene:03d}';directory.mkdir(exist_ok=True)
        for stage in ['capture','replay','teacher']:
            existing=[p for p in directory.glob(stage+'-*') if p.is_dir()]
            complete=[p for p in existing if (p/'result.json').exists() and json.loads((p/'result.json').read_text()).get('completed')]
            if complete:
                assert len(complete)==1;folder=complete[0]
                meta=json.loads((folder/'runner_provenance.json').read_text());assert meta['code']==code and meta['protocol_sha256']==sha
            else:
                assert len(existing)<2,('Two attempts already used',scene,stage)
                folder=directory/f'{stage}-{len(existing)+1:02d}'
                base=[sys.executable,str(scripts/({'capture':'capture_cube_cem.py','replay':'diagnose_cube_candidates.py','teacher':'probe_cube_teacher_forcing.py'}[stage])),
                      '--root',str(a.root),'--output',str(folder)]
                if stage=='capture':base+=['--reference',str(a.prepared/'bank-reference'),'--scene',str(scene),'--dataset',str(a.prepared/'fresh.h5'),'--exclude-expert']
                elif stage=='replay':base+=['--reference',str(a.prepared/'bank-reference'),'--bank-dir',str(capture),'--dataset',str(a.prepared/'fresh.h5')]
                else:
                    single=directory/'teacher-selection.json'
                    if not single.exists():single.write_text(json.dumps({'all_scene_ids':[scene],'frozen_confirmation_protocol_sha256':sha}))
                    base+=['--run',str(a.output),'--protocol',str(single),'--bank-mode','mixed']
                log=directory/f'{folder.name}.log';start=time.monotonic();print('START',scene,stage,flush=True)
                with log.open('x') as f:
                    try:subprocess.run(base,stdout=f,stderr=subprocess.STDOUT,check=True)
                    except BaseException:
                        folder.mkdir(exist_ok=True)
                        (folder/'runner_failure.json').write_text(json.dumps({'command':base,'protocol_sha256':sha,'code':code}));raise
                (folder/'runner_provenance.json').write_text(json.dumps({'code':code,'protocol_sha256':sha,'seconds':time.monotonic()-start,'job':os.environ.get('SLURM_JOB_ID')}))
                print('COMPLETE',scene,stage,round(time.monotonic()-start,1),flush=True)
            if stage=='capture':capture=folder
        return scene
    with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(run,ids))
    print('SHARD COMPLETE',a.shard,len(ids),flush=True)


if __name__=='__main__':main()
