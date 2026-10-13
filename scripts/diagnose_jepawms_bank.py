"""JEPA-WMs P/T/E on previously frozen LeWM candidate banks, CPU only."""
import argparse,json,os,time,hashlib
from pathlib import Path
import numpy as np
from jepawms_model_adapter import JepaAdapter,file_sha


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ['source','weights','training-data','dataset','protocol','bank','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--task',choices=['cube','pusht'],required=True)
    p.add_argument('--checkpoint',default='jepa-latest.pth.tar');p.add_argument('--proprio-bank',type=Path)
    p.add_argument('--cube-v2-bank',type=Path)
    p.add_argument('--encoder-repo',type=Path,required=True);p.add_argument('--torch-hub-dir',type=Path,required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--scores',choices=['PE','PTE'],default='PTE');p.add_argument('--limit',type=int);p.add_argument('--batch',type=int,default=4)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import h5py,hdf5plugin,torch
    os.environ['JEPAWM_DINOV2_REPO']=str(a.encoder_repo.resolve());torch.hub.set_dir(str(a.torch_hub_dir.resolve()))
    encoder_sha=file_sha(a.torch_hub_dir/'checkpoints/dinov2_vits14_pretrain.pth')
    assert encoder_sha=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
    cfg=json.loads(a.protocol.read_text());scenes=cfg['scenes']
    if a.task=='cube':scenes=[s for s in scenes if s['scene'] in cfg['all_scene_ids']]
    scenes=scenes[a.shard::a.shards]
    if a.limit:scenes=scenes[:a.limit]
    model=JepaAdapter(a.source,a.weights,a.training_data,a.checkpoint)
    identity=dict(task=a.task,protocol_sha256=file_sha(a.protocol),checkpoint=model.provenance,encoder_sha256=encoder_sha,
                  encoder_source_sha256=file_sha(a.encoder_repo/'source_manifest.json'),
                  source=str(a.source),scenes=[s['scene'] for s in scenes],batch=a.batch,
                  scores=a.scores,script_sha256=file_sha(Path(__file__)),adapter_sha256=file_sha(Path(__file__).with_name('jepawms_model_adapter.py')),
                  score_steps=[5,10,15,20,25],scope='Frozen candidate diagnostic, no CEM changes or model training')
    if a.cube_v2_bank:
        assert a.task=='cube' and (a.cube_v2_bank/'protocol.json').exists()
        identity['v2_protocol_sha256']=file_sha(a.cube_v2_bank/'protocol.json')
    (a.output/'protocol_identity.json').write_text(json.dumps(identity,indent=2))
    with h5py.File(a.dataset) as data:
        for scene in scenes:
            start_time=time.monotonic();sid=scene['scene'];row=scene['row'];dest=a.output/f'scene-{sid:03d}';dest.mkdir()
            initial=data['pixels'][row];goal=data['pixels'][row+25]
            if a.task=='pusht':
                paths=list(a.bank.glob(f'worker-*/scene-{sid:03d}'));assert len(paths)==1;src=paths[0]
                actions=np.load(src/'actions.npy',allow_pickle=False);bank_result=json.loads((src/'result.json').read_text())
                with np.load(src/'replay_pixels.npz') as z:frames=z['pixels'].copy()
                with np.load(src/'features.npz') as z:states=z['states'][:,[4,9,14,19,24]].copy()
                assert frames.shape[:2]==(62,5) and states.shape[:2]==(62,5)
                props=states[:,:,[0,1,5,6]];initial_prop=data['proprio'][row]
                success=np.array([x[-1]['success'] for x in bank_result['physical']],bool)
                action_hash=file_sha(src/'actions.npy');names=list(range(62))
            else:
                src=a.bank/f'scene-{sid:03d}'
                def complete(stage):
                    pp=[x for x in src.glob(stage+'-*') if (x/'result.json').exists() and json.loads((x/'result.json').read_text()).get('completed')]
                    assert len(pp)==1;return pp[0]
                capture=complete('capture');bc=json.loads((capture/'config.json').read_text());names=bc['candidates'][:62]
                actions=np.load(capture/'candidate_actions.npy',allow_pickle=False)[0,:62]
                props=None
                if a.cube_v2_bank:
                    from cube_v2_bank import load_scene
                    frames,props,success=load_scene(a.cube_v2_bank,sid,capture)
                else:
                    replay=complete('replay')
                    frames=np.stack([np.load(replay/f'{name}_actual.npz',allow_pickle=False)['pixels'][0] for name in names])
                    rr=json.loads((replay/'measurements.json').read_text());end={x['candidate']:x['endpoint_success'] for x in rr if x['step']==25};success=np.array([end[n] for n in names],bool)
                if a.scores=='PTE' and not a.cube_v2_bank:
                    assert a.proprio_bank is not None
                    matches=list(a.proprio_bank.glob(f'worker-*/scene-{sid:03d}'));assert len(matches)==1
                    pm=json.loads((matches[0]/'result.json').read_text());assert pm['completed'] and pm['physical_distance_match']
                    assert pm['action_sha256']==file_sha(capture/'candidate_actions.npy')
                    props=np.load(matches[0]/'proprio.npy',allow_pickle=False)
                initial_prop=np.concatenate([np.asarray(data[k][row]).reshape(-1) for k in model.cfg['data']['custom']['proprio_keys']])
                action_hash=file_sha(capture/'candidate_actions.npy')
            assert actions.shape[0]==62 and np.isfinite(actions).all() and np.abs(actions).max()<=1.000001
            scores={k:[] for k in a.scores};errors={k:[] for k in a.scores if k!='E'};witnesses=[]
            for lo in range(0,62,a.batch):
                hi=min(62,lo+a.batch)
                ss,ee,ww=model.score(initial,initial_prop,goal,frames[lo:hi],None if a.scores=='PE' else props[lo:hi],actions[lo:hi],native_check=lo==0)
                for k in scores:scores[k].append(ss[k])
                for k in errors:errors[k].append(ee[k])
                witnesses.append((lo,ss,ww))
            scores={k:np.concatenate(v) for k,v in scores.items()};errors={k:np.concatenate(v) for k,v in errors.items()}
            selected={k:int(v[:,-1].argmin()) for k,v in scores.items()}
            witnesses_out={'goal':witnesses[0][2]['goal']}
            for k,index in selected.items():
                lo,ss,w=next(x for x in witnesses if x[0]<=index<x[0]+len(x[1][k]));assert lo+w[k+'_index']==index
                witnesses_out[k]=w[k]
                np.testing.assert_allclose(np.square(w[k]-w['goal']).sum(),scores[k][index,-1],rtol=2e-5,atol=2e-3)
            np.savez_compressed(dest/'scores.npz',**scores,**{k+'_mse':v for k,v in errors.items()},success=success)
            np.savez_compressed(dest/'selected_features.npz',**witnesses_out)
            result=dict(completed=True,scene=sid,row=row,original_episode=scene.get('original_episode',scene.get('episode',sid)),
                        coverage=bool(success.any()),selected=selected,selected_success={k:bool(success[i]) for k,i in selected.items()},
                        candidates=names,action_sha256=action_hash,first_step_P_T_equal=True if a.scores=='PTE' else None,native_P_cost_check=True,
                        seconds=time.monotonic()-start_time)
            (dest/'result.json').write_text(json.dumps(result,indent=2));print('COMPLETE',a.task,sid,result['selected_success'],result['seconds'],flush=True)
    (a.output/'result.json').write_text(json.dumps(dict(completed=True,scenes=len(scenes))))


if __name__=='__main__':main()
