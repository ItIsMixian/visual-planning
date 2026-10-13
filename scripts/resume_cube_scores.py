"""Restart-safe scene scheduling around an unchanged frozen Cube scorer.

Each invocation of the scientific scorer uses a fresh output directory and the
same protocol/candidate batch size. Only complete, verified scenes are reused.
"""
import argparse,datetime,hashlib,json,os,subprocess,sys,uuid,zipfile
from pathlib import Path
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(folder,sid,row,action_hash,success):
    r=json.loads((folder/'result.json').read_text())
    assert r['completed'] and r['scene']==sid and r['row']==row and r['action_sha256']==action_hash
    for name in ('scores.npz','selected_features.npz'):
        with zipfile.ZipFile(folder/name) as z:assert z.testzip() is None
    with np.load(folder/'scores.npz',allow_pickle=False) as z:
        scores={k:z[k] for k in ('P','T','E')}
        np.testing.assert_array_equal(z['success'],success)
        np.testing.assert_array_equal(scores['P'][:,0],scores['T'][:,0])
        for key in ('P_mse','T_mse'):
            assert z[key].shape==(62,5) and np.isfinite(z[key]).all() and (z[key]>=0).all()
    selected={k:int(x[:,-1].argmin()) for k,x in scores.items()}
    assert selected==r['selected'] and r['first_step_P_T_equal']
    assert {k:bool(success[i]) for k,i in selected.items()}==r['selected_success']
    with np.load(folder/'selected_features.npz',allow_pickle=False) as z:
        for k,x in scores.items():
            assert x.shape==(62,5) and np.isfinite(x).all()
            np.testing.assert_allclose(np.square(z[k]-z['goal']).sum(),x[selected[k],-1],rtol=2e-5,atol=2e-3)
    return r


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--worker',type=int,required=True)
    a=p.parse_args();c=json.loads(a.config.read_text());out=Path(c['output'])
    selection=Path(c['selection']);v2=Path(c['v2_bank'])
    assert sha(selection)==c['selection_sha256'] and sha(v2/'protocol.json')==c['v2_protocol_sha256']
    for path,digest in c['source_hashes'].items():assert sha(path)==digest
    cfg=json.loads(selection.read_text());ids=cfg['all_scene_ids']
    scene_info={s['scene']:s for s in cfg['scenes']}
    order=ids if c['model']=='lewm' else [s['scene'] for s in cfg['scenes'] if s['scene'] in ids]
    assert len(order)==len(ids) and set(order)==set(ids)
    assigned=ids[a.worker::c['workers']]
    dest=out/f'worker-{a.worker}';dest.mkdir(exist_ok=True)
    if (dest/'protocol_identity.json').exists():
        identity=json.loads((dest/'protocol_identity.json').read_text())
        assert identity['restart_safe_config_sha256']==sha(a.config)
        assert identity['protocol_sha256']==c['selection_sha256'] and identity['v2_protocol_sha256']==c['v2_protocol_sha256']
    attempt=out/'attempts'/dest.name/uuid.uuid4().hex;attempt.mkdir(parents=True,exist_ok=False)
    (attempt/'identity.json').write_text(json.dumps(dict(config_sha256=sha(a.config),wrapper_sha256=sha(__file__),assigned=assigned),indent=2))
    deadline=datetime.datetime(2026,10,14,11,tzinfo=datetime.timezone.utc)
    for sid in assigned:
        row=scene_info[sid]['row'];sources=list(v2.glob(f'worker-*/scene-{sid:03d}'));assert len(sources)==1
        physical=json.loads((sources[0]/'result.json').read_text());assert physical['completed']
        assert sorted(x['index'] for x in physical['candidates'])==list(range(62))
        success=np.array([next(x['terminal_success'] for x in physical['candidates'] if x['index']==k) for k in range(62)],bool)
        target=dest/f'scene-{sid:03d}'
        if target.exists():
            validate(target,sid,row,physical['action_sha256'],success)
            continue
        old=list((out/'attempts'/dest.name).glob(f'*/scene-{sid:03d}/scene-{sid:03d}/result.json'))
        completed=[]
        for f in old:
            try:
                parent_identity=json.loads((f.parent.parent/'protocol_identity.json').read_text())
                marker=json.loads(f.read_text())
                if not marker.get('completed'):continue
                for name in ('scores.npz','selected_features.npz'):
                    with zipfile.ZipFile(f.parent/name) as archive:
                        if archive.testzip() is not None:raise zipfile.BadZipFile('CRC failure')
            except (OSError,json.JSONDecodeError,zipfile.BadZipFile,EOFError):
                print('PRESERVE_INCOMPLETE_ATTEMPT',str(f.parent),flush=True)
                continue
            assert parent_identity['protocol_sha256']==c['selection_sha256'] and parent_identity['v2_protocol_sha256']==c['v2_protocol_sha256']
            validate(f.parent,sid,row,physical['action_sha256'],success);completed.append(f.parent)
        if completed:
            source=completed[0]
        else:
            seconds=int((deadline-datetime.datetime.now(datetime.timezone.utc)).total_seconds())
            if seconds<=0:raise RuntimeError('Deadline reached; no new scoring')
            folder=attempt/f'scene-{sid:03d}'
            command=c['command']+['--shard',str(order.index(sid)),'--shards',str(len(order)),'--output',str(folder)]
            subprocess.run(['timeout','--signal=TERM',str(seconds)]+command,check=True)
            source=folder/f'scene-{sid:03d}'
            validate(source,sid,row,physical['action_sha256'],success)
        identity=json.loads((source.parent/'protocol_identity.json').read_text())
        assert identity['protocol_sha256']==c['selection_sha256'] and identity['v2_protocol_sha256']==c['v2_protocol_sha256']
        if not (dest/'protocol_identity.json').exists():
            identity['scene_ids']=assigned;identity['restart_safe_config_sha256']=sha(a.config)
            if isinstance(identity.get('scenes'),list):identity['scenes']=assigned
            staged_identity=attempt/'published-identity.json'
            staged_identity.write_text(json.dumps(identity,indent=2))
            os.link(staged_identity,dest/'protocol_identity.json')
        else:
            previous=json.loads((dest/'protocol_identity.json').read_text())
            assert previous['restart_safe_config_sha256']==sha(a.config)
            for key in ('checkpoint','encoder_sha256','encoder_source_sha256','adapter_sha256','script_sha256','forecast_sha256'):
                assert previous.get(key)==identity.get(key),(key,'Scoring identity changed')
        # Atomic directory publication: source arrays are never modified.
        source.rename(target)
        print('COMPLETE',c['model'],sid,flush=True)
    result=dict(completed=True,scenes=len(assigned),scene_ids=assigned)
    (attempt/'result.json').write_text(json.dumps(result))
    if not (dest/'result.json').exists():
        os.link(attempt/'result.json',dest/'result.json')


if __name__=='__main__':main()
