"""Frozen-bank oracle-history diagnostic, no simulation, encoder or training.

Replace each predictor context by recorded real features at the same timesteps.
This is NOT a deployable planner: later candidate-specific states are privileged.
Reproduce archived free rollout before interpreting teacher-forced predictions.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time
import traceback


def forecast(model, initial, actual, actions, history, teacher):
    import torch
    act = model.action_encoder(actions)
    generated = [initial]
    for t in range(actions.shape[1]):
        context = torch.cat([initial[:, None], actual[:, :t]], dim=1) if teacher else torch.stack(generated, dim=1)
        lo = max(0, t+1-history)
        generated.append(model.predict(context[:, lo:t+1], act[:, lo:t+1])[:, -1])
    return torch.stack(generated[1:], dim=1)


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ('root','run','protocol','output'):
        ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--limit',type=int)
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--shards',type=int,default=1)
    ap.add_argument('--bank-mode',choices=['mixed','final'],default='mixed')
    ap.add_argument('--prediction-batch-size',type=int,default=60)
    args=ap.parse_args(); out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    save=lambda name,value:(out/name).write_text(json.dumps(value,indent=2),encoding='utf-8')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    try:
        import numpy as np
        import torch
        from cube_model_adapter import load_cube_model
        torch.set_num_threads(4); torch.manual_seed(42)
        for name in ('probe_cube_teacher_forcing.py','cube_model_adapter.py'):
            shutil.copy2(Path(__file__).with_name(name),out/name)
        model,cfg=load_cube_model(args.root.resolve(),save)
        protocol=json.loads(args.protocol.read_text()); ids=protocol['all_scene_ids']
        assert 1 <= args.shards <= 3 and 0 <= args.shard < args.shards
        ids=ids[args.shard::args.shards]
        if args.limit: ids=ids[:args.limit]
        save('config.json',dict(scene_ids=ids,history=cfg['predictor']['num_frames'],bank_mode=args.bank_mode,prediction_batch_size=args.prediction_batch_size,
            protocol_sha256=sha(args.protocol),threads=4,seed=42,oracle=True,
            shard=args.shard,shards=args.shards,
            description='Real history versus autoregressive history; candidate bank, weights, actions unchanged',
            versions={k:importlib.metadata.version(k) for k in ['torch','numpy','transformers','stable-worldmodel']},
            script_sha256=sha(Path(__file__))))
        for scene in ids:
            start=time.monotonic();folder=args.run/f'scene-{scene:03d}'
            def complete(stage):
                matches=[p for p in folder.glob(stage+'-*') if (p/'result.json').exists()
                         and json.loads((p/'result.json').read_text()).get('completed')]
                assert len(matches)==1,(scene,stage,len(matches))
                return matches[0]
            replay,capture=complete('replay'),complete('capture')
            bankcfg=json.loads((capture/'config.json').read_text());names=bankcfg['candidates']
            assert bankcfg['scene_ids']==[scene] and len(names) in ([62,63] if args.bank_mode=='mixed' else [300])
            if args.bank_mode=='mixed':
                expected=[f'cem_{t:02d}_{j}' for t in range(30) for j in range(2)]+['cem_final','zero']
                assert names in [expected,expected+['expert']]
            if args.bank_mode=='final':assert names==[f'final_{i:03d}' for i in range(300)]
            with np.load(replay/'predicted_features.npz',allow_pickle=False) as f:
                initial=torch.from_numpy(f['initial']).expand(len(names),-1).clone()
                goal=torch.from_numpy(f['goal'])
                archived=torch.from_numpy(f['predicted'][0])
            features=[];inputs=[]
            for name in names:
                path=replay/f'{name}_actual.npz'
                with np.load(path,allow_pickle=False) as f:
                    raw=f['features']; features.append(raw[0])
                # Hash only used feature tensor bytes; large pixel members are not loaded.
                inputs.append(dict(candidate=name,feature_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
            actual=torch.from_numpy(np.stack(features))
            bank=np.load(replay/'candidate_actions.npy',allow_pickle=False)
            mean=np.asarray(bankcfg['scaler']['mean']);scale=np.asarray(bankcfg['scaler']['scale'])
            actions=torch.from_numpy(((bank[0]-mean)/scale).reshape(len(names),5,25)).float()
            assert args.prediction_batch_size>0
            with torch.inference_mode():
                def batched(teacher):
                    return torch.cat([forecast(model,initial[i:i+args.prediction_batch_size],actual[i:i+args.prediction_batch_size],actions[i:i+args.prediction_batch_size],cfg['predictor']['num_frames'],teacher)
                                      for i in range(0,len(names),args.prediction_batch_size)])
                free=batched(False)
                torch.testing.assert_close(free,archived,rtol=2e-4,atol=2e-4)
                forced=batched(True)
                torch.testing.assert_close(forced[:,0],free[:,0],rtol=0,atol=0)
            measurements=json.loads((replay/'measurements.json').read_text())
            original={(r['candidate'],r['step']):r for r in measurements}
            rows=[]
            for i,name in enumerate(names):
                for t in range(5):
                    old=original[name,(t+1)*5]
                    free_cost=float(((free[i,t]-goal[0])**2).sum())
                    actual_cost=float(((actual[i,t]-goal[0])**2).sum())
                    np.testing.assert_allclose([free_cost,actual_cost],
                        [old['predicted_goal_cost'],old['actual_goal_cost']],rtol=2e-4,atol=.003)
                    rows.append(dict(old,teacher_goal_cost=float(((forced[i,t]-goal[0])**2).sum()),
                                     teacher_prediction_error=float(((forced[i,t]-actual[i,t])**2).sum())))
            save(f'scene-{scene:03d}.json',dict(scene=scene,completed=True,rows=rows,
                free_rollout_reproduced=True,first_step_equal=True,feature_hashes=inputs,
                inputs={p.name:sha(p) for p in [capture/'config.json',replay/'candidate_actions.npy',
                        replay/'predicted_features.npz',replay/'measurements.json']},seconds=time.monotonic()-start))
            print(json.dumps(dict(scene=scene,completed=True,seconds=round(time.monotonic()-start,2))),flush=True)
        save('result.json',dict(completed=True,scenes=len(ids),rows=sum(len(json.loads((out/f'scene-{i:03d}.json').read_text())['rows']) for i in ids)))
    except Exception:
        save('failure.json',dict(traceback=traceback.format_exc()));raise


if __name__=='__main__': main()
