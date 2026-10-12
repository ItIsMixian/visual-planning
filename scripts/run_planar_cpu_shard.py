"""Run six independent four-thread CPU workers per allocated node."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(__doc__)
    for n in ['root','protocol','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--node-shard',type=int,required=True);p.add_argument('--nodes',type=int,default=3)
    p.add_argument('--model',choices=['lewm','cjepa'],default='lewm')
    p.add_argument('--cjepa-protocol',type=Path);p.add_argument('--bank',type=Path)
    p.add_argument('--prior-bank',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(a.protocol.read_text());env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
    def worker(i):
        idx=a.node_shard*6+i
        cmd=[sys.executable,'-u',str(Path(__file__).with_name('diagnose_lewm_planar.py')),
            '--root',str(a.root),'--dataset',cfg['dataset'],'--task',cfg['task'],
            '--protocol',str(a.protocol),'--output',str(a.output/f'worker-{idx:02d}'),
            '--shard',str(idx),'--shards',str(a.nodes*6)]
        if a.prior_bank:cmd+=['--prior-bank',str(a.prior_bank)]
        if a.model=='cjepa':
            assert a.cjepa_protocol and a.bank
            cmd=[sys.executable,'-u',str(Path(__file__).with_name('diagnose_cjepa_shared_bank.py')),
                '--root',str(a.root),'--protocol',str(a.protocol),'--cjepa_protocol',str(a.cjepa_protocol),
                '--bank',str(a.bank),'--output',str(a.output/f'worker-{idx:02d}'),
                '--shard',str(idx),'--shards',str(a.nodes*6)]
        with (a.output/f'worker-{idx:02d}.log').open('w') as log:
            result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
        return dict(worker=idx,returncode=result.returncode,command=cmd)
    with ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(worker,range(6)))
    (a.output/'workers.json').write_text(json.dumps(results,indent=2))
    if any(r['returncode'] for r in results):raise SystemExit(1)


if __name__=='__main__':main()
