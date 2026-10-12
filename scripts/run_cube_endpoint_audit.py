"""Replay predetermined subsets, recording exact first-success and fixed endpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--shards',type=int,default=3)
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--parent-comparison',choices=['strict','audit'],default='strict')
    args=ap.parse_args();protocol=json.loads(args.protocol.read_text());release=Path(__file__).resolve().parent
    source=args.root/'runs/cube193-final-round-001';args.output.mkdir(exist_ok=True,parents=True)
    def run(s):
        scene=s['scene'];folder=args.output/f'scene-{scene:03d}'
        if (folder/'verified.json').exists():return scene
        folder.mkdir(exist_ok=False);bank=folder/'bank';bank.mkdir()
        captures=[p for p in (source/f'scene-{scene:03d}').glob('capture-*') if (p/'result.json').exists()]
        oldreplay=[p for p in (source/f'scene-{scene:03d}').glob('replay-*') if (p/'result.json').exists()]
        assert len(captures)==len(oldreplay)==1
        cfg=json.loads((captures[0]/'config.json').read_text());idx=s['indices']
        cfg['candidates']=[cfg['candidates'][j] for j in idx]
        cfg['captured_costs']=np.asarray(cfg['captured_costs'])[:,idx].tolist()
        cfg['selection']='Frozen uniform subset from final300; exact endpoint diagnostic'
        cfg['subset_indices']=idx;cfg['parent_config_sha256']=hashlib.sha256((captures[0]/'config.json').read_bytes()).hexdigest()
        (bank/'config.json').write_text(json.dumps(cfg,indent=2))
        np.save(bank/'candidate_actions.npy',np.load(captures[0]/'candidate_actions.npy',allow_pickle=False)[:,idx])
        out=folder/'replay'
        cmd=[sys.executable,str(release/'diagnose_cube_candidates.py'),'--root',str(args.root),'--reference',str(oldreplay[0]),'--bank-dir',str(bank),'--output',str(out),'--prediction-batch-size','60','--record-first-success']
        with (folder/'replay.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        old={(r['candidate'],r['step']):r for r in json.loads((oldreplay[0]/'measurements.json').read_text())}
        new={(r['candidate'],r['step']):r for r in json.loads((out/'measurements.json').read_text())}
        assert len(new)==len(idx)*5
        parent_diffs={k:max(abs(r[k]-old[key][k]) for key,r in new.items()) for k in ['actual_distance_m','actual_goal_cost','predicted_goal_cost']}
        label_flips=sum((r['actual_distance_m']<=.04)!=(old[key]['actual_distance_m']<=.04) for key,r in new.items())
        for key,r in new.items():
            # Predicted costs still must reproduce; repeat simulation differences
            # are quantified separately in audit mode, never silently discarded.
            np.testing.assert_allclose(r['predicted_goal_cost'],old[key]['predicted_goal_cost'],rtol=2e-4,atol=.003)
            if args.parent_comparison=='strict':
                np.testing.assert_allclose(r['actual_distance_m'],old[key]['actual_distance_m'],rtol=0,atol=1e-7)
                np.testing.assert_allclose(r['actual_goal_cost'],old[key]['actual_goal_cost'],rtol=2e-4,atol=.003)
        states=[r for group in json.loads((out/'physical_states.json').read_text()) for r in group]
        stopped=json.loads((out/'first_success_measurements.json').read_text());assert len(stopped)==len(idx)
        for r in stopped:
            trace=sorted([x for x in states if x['candidate']==r['candidate']],key=lambda x:x['step'])
            expected=next((x for x in trace if x['distance_m']<=.04),trace[-1])
            assert r['stopping_step']==expected['step']
            np.testing.assert_allclose(r['actual_distance_m'],expected['distance_m'],rtol=0,atol=1e-10)
            if r['stopping_step']%5==0:np.testing.assert_allclose(r['actual_goal_cost'],new[r['candidate'],r['stopping_step']]['actual_goal_cost'],rtol=2e-4,atol=.003)
        (folder/'verified.json').write_text(json.dumps({'passed':True,'scene':scene,'candidates':len(idx),'parent_comparison_mode':args.parent_comparison,'parent_max_differences':parent_diffs,'parent_success_label_flips':label_flips,'fixed_replay_matches_parent':True if args.parent_comparison=='strict' else None,'first_success_step_matches_physical_trace':True,'protocol_sha256':hashlib.sha256(args.protocol.read_bytes()).hexdigest()},indent=2))
        print('VERIFIED',scene,len(idx),flush=True);return scene
    todo=protocol['scenes'][args.shard::args.shards]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(run,todo))
    print('SHARD_COMPLETE',args.shard,len(results),flush=True)


if __name__=='__main__':main()
