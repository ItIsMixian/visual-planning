"""Reconstruct noisy expert replay from public action statistics, not author code.



This deliberately reuses training demonstration starts. Outputs MUST remain

labelled partially unseen, and multiple draws share an original-demo cluster.

"""

import argparse,os,json,hashlib,importlib.util,importlib.metadata,time,traceback

from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES='',SDL_VIDEODRIVER='dummy',SDL_AUDIODRIVER='dummy',OMP_NUM_THREADS='1')

import numpy as np



def run_episode(cfg,source,index,out,base_index=None,noise_level=None):

    import torch,h5py,av

    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);begin=time.monotonic()

    spec=importlib.util.spec_from_file_location('audited_pusht_source',source/'pusht_original_env.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

    base=np.load(source/'base_demonstrations.npz');seeds=np.random.SeedSequence([cfg['seed'],index]).generate_state(3).tolist();rng=np.random.default_rng(seeds[0]);b=int(rng.integers(len(base['lengths'])));level=int(rng.integers(len(cfg['noise_sigmas'])));b=b if base_index is None else base_index;level=level if noise_level is None else noise_level;sigma=cfg['noise_sigmas'][level];n=int(base['lengths'][b]);actions=base['actions'][b,:n]+np.random.default_rng(seeds[1]).normal(0,sigma,size=(n,2));initial=base['states'][b].astype(float);original=int(base['original_ids'][b])

    np.random.seed(seeds[2]);env=module.PushTEnv(legacy=False,relative=True,action_scale=100,with_velocity=True,with_target=True,render_size=224,render_action=False,reset_to_state=initial)

    env.seed(seeds[2]);states=[];frames=[]

    try:

        obs,state=env.reset();states.append(state.copy());frames.append(obs['visual'].copy())

        for action in actions[:-1]:

            obs,_,_,info=env.step(action);states.append(info['state'].copy());frames.append(obs['visual'].copy())

        frames=np.stack(frames);raw_states=np.stack(states);states=raw_states.astype(np.float32);assert frames.shape==(n,224,224,3)

        if cfg.get('frame_storage') == 'lossless_npz':
            np.savez_compressed(out/'frames.npz',pixels=frames)
            decoded=frames
        else:
            video=out/'trajectory.mp4'
            with av.open(str(video),'w') as container:
                stream=container.add_stream('libx264',rate=30);stream.width=224;stream.height=224;stream.pix_fmt='yuv420p';stream.bit_rate=1024000;stream.codec_context.thread_count=cfg['video']['threads'];stream.codec_context.thread_type=cfg['video']['thread_type']
                for frame in frames:
                    for packet in stream.encode(av.VideoFrame.from_ndarray(frame,format='rgb24')):container.mux(packet)
                for packet in stream.encode():container.mux(packet)
            with av.open(str(video)) as container:
                container.streams.video[0].codec_context.thread_count=1
                decoded=np.stack([f.to_ndarray(format='rgb24') for f in container.decode(video=0)])
            assert decoded.shape==frames.shape
        with h5py.File(out/'trajectory.h5','x') as f:

            f.create_dataset('pixels',data=decoded,compression='gzip',compression_opts=1,chunks=(1,224,224,3));f['state']=states;f['proprio']=states[:,[0,1,5,6]];f['action']=actions.astype(np.float32);f['ep_len']=np.array([n]);f['ep_offset']=np.array([0]);f['step_idx']=np.arange(n);f['original_episode']=np.full(n,original)

            f.attrs['novelty']=cfg['novelty']
            if cfg.get('frame_storage') == 'lossless_npz':
                f['state_full_precision']=raw_states;f['action_full_precision']=actions

        provenance={'episode':index,'original_episode_id':original,'base_index':b,'base_published_episode':b if cfg.get('source_split')=='val' else b*101,'noise_level':level,'sigma':sigma,'seeds':seeds,'config':cfg,'reconstruction':'a_baseline + iid Normal(0,sigma), inferred from published residuals; exact author RNG/program unavailable','initial_state_reuse':cfg.get('source_split','train')+' original demonstration reused','source_sha256':hashlib.sha256((source/'pusht_original_env.py').read_bytes()).hexdigest(),'versions':{k:importlib.metadata.version(k) for k in ['pymunk','gym','av','numpy']}}

        (out/'provenance.json').write_text(json.dumps(provenance,indent=2));result={'completed':True,'frames':n,'sigma':sigma,'original_episode_id':original,'source_reset_max_abs':float(abs(states[0]-initial).max()),'raw_pixel_sha256':hashlib.sha256(frames.tobytes()).hexdigest(),'codec_pixel_mae':float(abs(decoded.astype(float)-frames.astype(float)).mean()),'seconds':time.monotonic()-begin};(out/'result.json').write_text(json.dumps(result,indent=2));return result

    except Exception:

        (out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc()}));raise

    finally:env.close()



def main():

    p=argparse.ArgumentParser(__doc__)

    for k in ['root','config','source','output']:p.add_argument('--'+k,type=Path,required=True)

    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--repeatcheck',action='store_true');a=p.parse_args();cfg=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=True)

    assert cfg['novelty']=='partially_unseen_seen_starts'

    if cfg.get('phase')=='formal':

        gate=json.loads((a.root/cfg['distribution_gate']).read_text());assert gate['passed'] and gate['semantic_initial_reuse_fraction']==1.0

        pilot=json.loads((a.root/cfg['source_pilot_config']).read_text())

        for key in ['noise_sigmas','base_selection','action_units','video','novelty']:assert cfg[key]==pilot[key]

    if a.repeatcheck:

        import h5py

        for i in range(2):run_episode(cfg,a.source,0,a.output/f'repeat-{i}')

        with h5py.File(a.output/'repeat-0/trajectory.h5') as x,h5py.File(a.output/'repeat-1/trajectory.h5') as y:checks={k:bool(np.array_equal(x[k][:],y[k][:])) for k in ['state','action','proprio','pixels']}

        r={'completed':True,'passed':all(checks.values()),'checks':checks,'config_sha256':hashlib.sha256(a.config.read_bytes()).hexdigest()};(a.output/'repeatability.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True);assert r['passed']

    else:

        gate=json.loads((a.root/cfg['repeatability_gate']).read_text());assert gate['passed'] and gate['config_sha256']==hashlib.sha256(a.config.read_bytes()).hexdigest()

        for i in range(a.worker,cfg['episodes'],a.workers):print(json.dumps(run_episode(cfg,a.source,i,a.output/f'episode-{i:04d}')),flush=True)



if __name__=='__main__':main()

