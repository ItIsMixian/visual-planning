"""CPU frozen-encoder interventions on immutable Cube v2 development replays."""
import argparse, datetime, hashlib, json, os, sys, time, uuid
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from cube_score_interventions import regions, transform, feature_costs, VARIANTS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ('root','config','output'): ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--model',choices=['lewm','jepa'],required=True)
    ap.add_argument('--worker',type=int,default=0);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--pilot',action='store_true')
    a=ap.parse_args();c=json.loads(a.config.read_text());r=a.root
    deadline=datetime.datetime.fromisoformat(c['deadline_utc'].replace('Z','+00:00'))
    assert datetime.datetime.now(datetime.timezone.utc)<deadline
    for n,h in c['source_sha256'].items(): assert sha(Path(__file__).parent/n)==h,n
    a.output.mkdir(parents=True,exist_ok=True)
    attempt=a.output/('attempt-'+uuid.uuid4().hex);attempt.mkdir()
    save=lambda name,obj:(attempt/name).write_text(json.dumps(obj,indent=2))
    import torch
    torch.set_num_threads(4);torch.manual_seed(42)
    frozen=r/'runs/cube-v2-scoring-release-001';sys.path.insert(0,str(frozen))
    if a.model=='lewm':
        from cube_model_adapter import load_cube_model
        from torchvision.transforms import v2
        m,_=load_cube_model(r,save)
        prep=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225]),v2.Resize(224)])
        def encode(x):return m.encode({'pixels':prep(torch.from_numpy(x.copy()).permute(0,3,1,2))[:,None]})['emb'][:,-1]
        adapter=frozen/'cube_model_adapter.py'
    else:
        from jepawms_model_adapter import JepaAdapter
        os.environ['JEPAWM_DINOV2_REPO']=str(r/'runs/jepawms-dinov2-source-001')
        torch.hub.set_dir(str(r/'runs/jepawms-hf-assets-001/torch_hub'))
        m=JepaAdapter(r/'runs/jepawms-source-intake-001/source/49b87f6f4a8c620a509e51069676be24eb110338',r/'runs/jepawms-hf-assets-001/cube',r/'data/lewm/ogbench/cube_single_expert.h5',checkpoint='inference.pt')
        encode=m.encode;save('model.json',m.provenance);adapter=frozen/'jepawms_model_adapter.py'
    save('identity.json',{'config_sha256':sha(a.config),'adapter_sha256':sha(adapter),'model':a.model,'torch':torch.__version__,'numpy':np.__version__,'device':'cpu'})
    ids=c['pilot_scene_ids'] if a.pilot else c['scene_ids']
    ids=ids[a.worker::a.workers]
    bank=r/c.get('physical_bank','runs/cube-v2-development-002')
    assert sha(bank/'protocol.json')==c['physical_protocol_sha256']
    with torch.inference_mode():
      for sid in ids:
        assert datetime.datetime.now(datetime.timezone.utc)<deadline
        dest=a.output/f'scene-{sid:03d}'
        if dest.exists():
            old=json.loads((dest/'result.json').read_text())
            assert old['completed'] and old['config_sha256']==sha(a.config) and old['model']==a.model
            assert sha(dest/'scores.npz')==old['scores_sha256']
            continue
        start=time.monotonic();hits=list(bank.glob(f'worker-*/scene-{sid:03d}'));assert len(hits)==1
        folder=hits[0];meta=json.loads((folder/'result.json').read_text());assert meta['completed']
        source=r/c.get('source_windows','runs/diagnostic-hf-export-002/payload/cube_development_v2/scenes')/f'{sid:06d}/source_window.npz'
        with np.load(source,allow_pickle=False) as z:goal=z['pixels'][25].copy()
        pixels=[goal];labels=[];dist=[]
        for k in range(62):
            p=folder/f'candidate-{k:03d}.npz';record=next(v for v in meta['candidates'] if v['index']==k)
            assert sha(p)==record['sha256']
            with np.load(p,allow_pickle=False) as z:
                pixels.append(z['pixels'][24].copy());labels.append(bool(z['success'][24]));dist.append(float(z['distance_m'][24]))
                assert labels[-1]==record['terminal_success'] and dist[-1]==record['terminal_distance_m']
        images=np.stack(pixels);reg=regions(goal,c['region_side'],c['min_red_pixels']);scores={};original=None
        for v in (('original',) if c.get('feature_only') else VARIANTS):
            changed=transform(images,reg,v,c['fill_rgb']);features=torch.cat([encode(changed[i:i+4]) for i in range(0,63,4)])
            native=(features[1:]-features[0]).float().square().flatten(1).sum(1).cpu().numpy()
            scores[v]=native
            if v=='original':
                original=features.cpu().numpy(); fc=feature_costs(original);scores['cosine']=fc['cosine'];scores['feature_norm']=fc['candidate_norm']
        if c.get('feature_only'):
            from cube_token_region_scores import region_costs
            if reg['eligible']:
                weighted,_=region_costs(original,reg['goal_box'],reg['control_box'])
                np.testing.assert_allclose(weighted['full']*256,scores['original'],rtol=2e-5,atol=.002)
                for k in ['keep_goal','keep_control','erase_goal','erase_control']:scores['token_'+k+'64']=weighted[k]
            else:
                for k in c['variants'][1:]:scores[k]=scores['original'].copy()
        refs=list((r/c.get('reference_run',f'runs/cube-v2-development-{a.model}-002')).glob(f'worker-*/scene-{sid:03d}/scores.npz'));assert len(refs)==1
        rm=json.loads((refs[0].parent/'result.json').read_text());assert (meta['row'],meta['action_sha256'])==(rm['row'],rm['action_sha256'])
        with np.load(refs[0],allow_pickle=False) as z:
            ref=z['E'][:,-1].copy();assert np.array_equal(labels,z['success'])
        np.testing.assert_allclose(scores['original'],ref,rtol=2e-5,atol=2e-3)
        assert np.array_equal(np.flatnonzero(scores['original']==scores['original'].min()),np.flatnonzero(ref==ref.min())), 'baseline winner changed'
        temp=attempt/f'scene-{sid:03d}';temp.mkdir()
        np.savez_compressed(temp/'scores.npz',**scores,reference=ref,success=labels,distance_m=dist)
        np.savez_compressed(temp/'original_features.npz',features=original)
        if sid in c['pilot_scene_ids']:
            from PIL import Image
            for v in VARIANTS:Image.fromarray(transform(goal,reg,v,c['fill_rgb'])).save(temp/(v+'.png'))
        result=dict(completed=True,scene=sid,row=meta['row'],action_sha256=meta['action_sha256'],model=a.model,region=reg,
            config_sha256=sha(a.config),source_window_sha256=sha(source),scores_sha256=sha(temp/'scores.npz'),seconds=time.monotonic()-start,
            baseline_max_abs_error=float(np.max(abs(scores['original']-ref))),baseline_winner_equal=True)
        (temp/'result.json').write_text(json.dumps(result,indent=2));temp.rename(dest)
        print('COMPLETE',a.model,sid,round(result['seconds'],2),reg['eligible'],flush=True)
    save('completed.json',{'completed':True,'scene_ids':ids})


if __name__=='__main__':main()
