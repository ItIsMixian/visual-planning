"""Bounded CPU orchestration and verified packaging for temporal export."""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import zipfile
from pathlib import Path


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','release','output','archive']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();receipt=a.release/'full-submitted.json';assert not receipt.exists()
    cfg=json.loads((a.release/'protocol.json').read_text());ph=sha(a.release/'protocol.json')
    for sid in cfg['pilot_scene_ids']:
        folder=a.output/f'scene-{sid:03d}';m=json.loads((folder/'identity.json').read_text());assert m['completed'] and m['protocol_sha256']==ph and m['paired_sha256']==sha(folder/'paired.npz')
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_','SRUN_'))}
    env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol_sha256':ph,'timeout_seconds':5400,'gpu':0,'workers':[]}
    receipt.write_text(json.dumps(record,indent=2));processes=[]
    for worker in range(3):
        args=['timeout','5400',str(a.root/'.venv-jepawms/bin/python'),'-u',str(a.release/'export_cube_temporal_readout.py'),'--root',str(a.root),'--protocol',str(a.release/'protocol.json'),'--output',str(a.output),'--workers','3','--worker',str(worker)]
        with (a.release/f'full-worker-{worker}.log').open('x') as log:p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env,stdin=subprocess.DEVNULL)
        processes.append(p);record['workers'].append({'worker':worker,'pid':p.pid,'argv':args});receipt.write_text(json.dumps(record,indent=2))
    codes=[p.wait() for p in processes];(a.release/'exit-codes.json').write_text(json.dumps(codes));assert codes==[0,0,0],codes
    manifest={}
    for sid in cfg['scene_ids']:
        folder=a.output/f'scene-{sid:03d}';m=json.loads((folder/'identity.json').read_text());assert m['completed'] and m['protocol_sha256']==ph and m['paired_sha256']==sha(folder/'paired.npz');manifest[str(sid)]=m['paired_sha256']
    (a.output/'manifest.json').write_text(json.dumps({'completed':True,'scenes':193,'protocol_sha256':ph,'files':manifest},indent=2))
    with zipfile.ZipFile(a.archive,'x',zipfile.ZIP_STORED) as z:
        z.write(a.output/'manifest.json','manifest.json')
        for sid in cfg['scene_ids']:
            for name in ['paired.npz','identity.json']:
                p=a.output/f'scene-{sid:03d}'/name;z.write(p,str(p.relative_to(a.output)))
    parts=[]
    with a.archive.open('rb') as f:
        i=0
        while True:
            data=f.read(100_000_000)
            if not data:break
            p=a.archive.with_name(f'cube-temporal-part-{i:02d}.bin')
            with p.open('xb') as dest:dest.write(data)
            parts.append({'name':p.name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()});i+=1
    result={'completed':True,'archive_bytes':a.archive.stat().st_size,'archive_sha256':sha(a.archive),'parts':parts}
    (a.release/'archive-receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
