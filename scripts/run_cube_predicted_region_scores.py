"""Apply frozen goal-region costs to native JEPA predicted final features."""
import argparse,datetime,hashlib,json,os,sys,time,uuid
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from cube_token_region_scores import region_costs


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','config','output']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--worker',type=int,default=0);ap.add_argument('--workers',type=int,default=1);ap.add_argument('--pilot',action='store_true')
    a=ap.parse_args();c=json.loads(a.config.read_text());r=a.root;mode=c.get('prediction_mode','P');assert mode in ['P','T']
    end=datetime.datetime.fromisoformat(c['deadline_utc'].replace('Z','+00:00'));assert datetime.datetime.now(datetime.timezone.utc)<end
    for n,h in c['source_sha256'].items():assert sha(Path(__file__).parent/n)==h
    a.output.mkdir(parents=True,exist_ok=True);attempt=a.output/('attempt-'+uuid.uuid4().hex);attempt.mkdir()
    sys.path.insert(0,str(r/'runs/cube-v2-scoring-release-001'))
    from jepawms_model_adapter import JepaAdapter
    import torch
    from tensordict import TensorDict
    os.environ['JEPAWM_DINOV2_REPO']=str(r/'runs/jepawms-dinov2-source-001');torch.hub.set_dir(str(r/'runs/jepawms-hf-assets-001/torch_hub'))
    m=JepaAdapter(r/'runs/jepawms-source-intake-001/source/49b87f6f4a8c620a509e51069676be24eb110338',r/'runs/jepawms-hf-assets-001/cube',r/'data/lewm/ogbench/cube_single_expert.h5',checkpoint='inference.pt')
    (attempt/'identity.json').write_text(json.dumps({'config_sha256':sha(a.config),'checkpoint':m.provenance,'device':'cpu','torch':torch.__version__},indent=2))
    ids=(c['pilot_scene_ids'] if a.pilot else c['scene_ids'])[a.worker::a.workers]
    with torch.inference_mode():
      for sid in ids:
        assert datetime.datetime.now(datetime.timezone.utc)<end
        dest=a.output/f'scene-{sid:03d}'
        if dest.exists():
            old=json.loads((dest/'result.json').read_text());assert old['completed'] and old['config_sha256']==sha(a.config) and sha(dest/'scores.npz')==old['scores_sha256'];continue
        started=time.monotonic();src=r/c.get('region_source','runs/cube-score-intervention-jepa-001')/f'scene-{sid:03d}';meta=json.loads((src/'result.json').read_text());reg=meta['region']
        source=r/c.get('source_windows','runs/diagnostic-hf-export-002/payload/cube_development_v2/scenes')/f'{sid:06d}/source_window.npz';assert sha(source)==meta['source_window_sha256']
        with np.load(source,allow_pickle=False) as z:
            initial=z['pixels'][0].copy();goal=z['pixels'][25].copy();proprio=np.concatenate([np.asarray(z[k][0]).reshape(-1) for k in m.cfg['data']['custom']['proprio_keys']])
        candidates=r/c.get('candidate_bank','runs/cube-v2-development-inputs-002')/f'scene-{sid:03d}';caps=[x for x in candidates.glob('capture-*') if (x/'result.json').exists() and json.loads((x/'result.json').read_text()).get('completed')];assert len(caps)==1
        actionfile=caps[0]/'candidate_actions.npy';assert sha(actionfile)==meta['action_sha256'];raw=np.load(actionfile,allow_pickle=False)[0,:62];assert raw.shape==(62,25,5)
        iv,ip=m.encode(initial[None],proprio[None]);g=m.encode(goal[None]);actions=m.wm.preprocessor.normalize_actions(torch.as_tensor(raw,dtype=torch.float32)).reshape(62,5,-1)
        predictions=[]
        if mode=='T':
            bank=r/c.get('physical_bank','runs/cube-v2-development-002');assert sha(bank/'protocol.json')==c['physical_protocol_sha256']
            folders=list(bank.glob(f'worker-*/scene-{sid:03d}'));assert len(folders)==1
            physical=json.loads((folders[0]/'result.json').read_text());assert physical['action_sha256']==meta['action_sha256']
            histories=[];props=[]
            for k in range(62):
                path=folders[0]/f'candidate-{k:03d}.npz';record=next(x for x in physical['candidates'] if x['index']==k);assert sha(path)==record['sha256']
                with np.load(path,allow_pickle=False) as z:
                    histories.append(z['pixels'][[9,14,19]].copy());props.append(z['proprio'][[9,14,19]].copy())
            histories=np.stack(histories);props=np.stack(props)
        for lo in range(0,62,4):
            n=min(4,62-lo)
            if mode=='P':
                ctx=TensorDict({'visual':iv[:,None].expand(n,1,*iv.shape[1:]),'proprio':ip[:,None].expand(n,1,*ip.shape[1:])})
                predictions.append(m.wm.unroll(ctx,actions[lo:lo+n].transpose(0,1))['visual'][-1])
            else:
                v,q=m.encode(histories[lo:lo+n].reshape(-1,224,224,3),props[lo:lo+n].reshape(-1,props.shape[-1]))
                v=v.reshape(n,3,*v.shape[1:]);q=q.reshape(n,3,*q.shape[1:]);af=m.wm.model.encode_act(actions[lo:lo+n])
                predicted,_,_=m.wm.model.forward_pred(v,af[:,2:5],q);predictions.append(predicted[:,-1])
        p=torch.cat(predictions);native=(p-g).float().square().flatten(1).sum(1).cpu().numpy();features=torch.cat([g,p]).cpu().numpy()
        refs=list((r/c.get('reference_run','runs/cube-v2-development-jepa-002')).glob(f'worker-*/scene-{sid:03d}/scores.npz'));assert len(refs)==1
        with np.load(refs[0]) as z:ref=z[mode][:,-1].copy();labels=z['success'].copy()
        np.testing.assert_allclose(native,ref,rtol=2e-5,atol=.002);assert np.array_equal(np.flatnonzero(native==native.min()),np.flatnonzero(ref==ref.min()))
        with np.load(src/'scores.npz') as z:dist=z['distance_m'].copy();assert np.array_equal(labels,z['success'])
        scores={'original':native}
        if reg['eligible']:
            costs,_=region_costs(features,reg['goal_box'],reg['control_box']);np.testing.assert_allclose(costs['full']*256,native,rtol=2e-5,atol=.002)
            for k in ['keep_goal','keep_control','erase_goal','erase_control']:scores['token_'+k+'64']=costs[k]
        else:
            for k in c['variants'][1:]:scores[k]=native.copy()
        temp=attempt/f'scene-{sid:03d}';temp.mkdir();np.savez_compressed(temp/'scores.npz',**scores,reference=ref,success=labels,distance_m=dist)
        np.savez_compressed(temp/'predicted_features.npz',features=features)
        record=dict(completed=True,prediction_mode=mode,scene=sid,row=meta['row'],action_sha256=meta['action_sha256'],config_sha256=sha(a.config),region=reg,scores_sha256=sha(temp/'scores.npz'),baseline_max_abs_error=float(abs(native-ref).max()),seconds=time.monotonic()-started)
        (temp/'result.json').write_text(json.dumps(record,indent=2));temp.rename(dest);print('COMPLETE',sid,record['seconds'],flush=True)


if __name__=='__main__':main()
