"""Freeze the balanced noisy-validation scene bank before model evaluation."""
import argparse,datetime,hashlib,json
from pathlib import Path
import numpy as np


def main():
    import h5py
    p=argparse.ArgumentParser(__doc__)
    for key in ['collection','config','reference','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(exist_ok=False)
    cfg=json.loads(a.config.read_text());reference=json.loads(a.reference.read_text())
    results=[json.loads((a.collection/f'cell-{i:03d}/result.json').read_text()) for i in range(210)]
    assert [(r['original_episode'],r['noise_level']) for r in results]==[(i,j) for i in range(21) for j in range(10)]
    config_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    assert all(r['config_sha256']==config_hash for r in results)
    for i in range(210):assert json.loads((a.collection/f'cell-{i:03d}/repeatability.json').read_text())['passed']
    lengths=[]
    for r in results:
        with h5py.File(r['trajectory']) as f:lengths.append(len(f['state']))
    offsets=np.r_[0,np.cumsum(lengths)[:-1]];total=sum(lengths);target=a.output/'heldout.h5'
    with h5py.File(target,'x') as out,h5py.File(results[0]['trajectory']) as first:
        for k in ['pixels','state','proprio','action']:
            out.create_dataset(k,shape=(total,*first[k].shape[1:]),dtype=first[k].dtype,
                               compression='gzip',compression_opts=1,chunks=(1,*first[k].shape[1:]) if k=='pixels' else True)
        out['ep_len']=lengths;out['ep_offset']=offsets
        out['episode_idx']=np.repeat(np.arange(210),lengths)
        out['step_idx']=np.concatenate([np.arange(n) for n in lengths])
        out['original_episode']=np.repeat([r['original_episode'] for r in results],lengths)
        out['noise_level']=np.repeat([r['noise_level'] for r in results],lengths)
        for r,off,n in zip(results,offsets,lengths):
            with h5py.File(r['trajectory']) as f:
                for k in ['pixels','state','proprio','action']:out[k][off:off+n]=f[k][:]
    scenes=[dict(scene=i,episode=i,original_episode=r['original_episode'],noise_level=r['noise_level'],
                 sigma=r['sigma'],row=int(offsets[i]+r['start']),attempt=r['attempt']) for i,r in enumerate(results)]
    reference['reference_reset_checks']=reference.pop('reset_checks',[])
    reference.update(dataset=str(target),dataset_bytes=target.stat().st_size,scenes=scenes,
        sampled_episodes=210,independent_demonstrations=21,excluded_initial_success=[],
        scene_rule=cfg['scene_rule'],resampling_unit='episode',cluster_key='original_episode',
        statistics='21 original-demo clusters;10000 bootstrap seed42; paired P/T/E; per-demo means; clean105 separate',
        source_distribution='10 inferred Gaussian noise levels, balanced held-out21 demonstrations; lossless raw frames; equality to training distribution not assumed',
        train_isolation='21 validation demonstration IDs disjoint from training185 per public recipe; checkpoint training manifests unavailable; val previously used for validation, not an untouched test set',
        generation_config=cfg,generation_config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
        frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    protocol=a.output/'protocol.json';protocol.write_text(json.dumps(reference,indent=2))
    (a.output/'source_manifest.json').write_text(json.dumps(results,indent=2))
    h=hashlib.sha256()
    with target.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    (a.output/'freeze.json').write_text(json.dumps(dict(sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
        dataset_sha256=h.hexdigest(),scenes=210,independent_demonstrations=21,model_outcomes_seen=False),indent=2))
    print('FROZEN 210 scenes,21 demonstrations',flush=True)


if __name__=='__main__':main()
