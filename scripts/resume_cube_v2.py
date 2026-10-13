"""Recover only missing Cube v2 candidates into a new, fully paired bank.

The frozen replayer is invoked unchanged. Valid old arrays are linked into the
new bank; old outputs, including incomplete/corrupt files, are never altered.
"""
import argparse,datetime,hashlib,json,os,subprocess,sys,zipfile,uuid
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def valid_candidate(path,action):
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:return False
        with np.load(path,allow_pickle=False) as z:
            if not np.array_equal(z['actions'],action):return False
            if z['pixels'].shape!=(25,224,224,3) or z['pixels'].dtype!=np.uint8:return False
            if z['proprio'].shape!=(25,19):return False
            for k in ('qpos','qvel','ctrl','qacc','qacc_warmstart','integration_state','proprio','cube_pos'):
                if len(z[k])!=25 or not np.isfinite(z[k]).all():return False
            distance=np.linalg.norm(z['cube_pos']-z['goal_pos'],axis=-1)
            if not np.array_equal(distance,z['distance_m']):return False
            if not np.array_equal(distance<=.04,z['success']):return False
        return True
    except (OSError,ValueError,KeyError,zipfile.BadZipFile,EOFError):return False


def available_candidates(roots,sid,actions,protocol_hash,source_hashes,action_hash):
    """Find final and interrupted arrays, rejecting conflicting valid copies."""
    found={}
    for root in roots:
        dirs=list(root.glob(f'worker-*/scene-{sid:03d}'))
        dirs+=list(root.glob(f'partials/scene-{sid:03d}/scene-{sid:03d}'))
        dirs+=list(root.glob(f'attempts/worker-*/*/scene-{sid:03d}/scene-{sid:03d}'))
        for folder in dirs:
            identity=folder.parent/'identity.json'
            meta=folder/'result.json'
            recorded={}
            if identity.exists():
                record=json.loads(identity.read_text())
                assert record['protocol_sha256']==protocol_hash and record['source_hashes']==source_hashes
            elif meta.exists():
                record=json.loads(meta.read_text())
                assert record['completed'] and record['scene']==sid and record['action_sha256']==action_hash
                recorded={x['index']:x['sha256'] for x in record['candidates']}
            else:
                # A crashed materialization is not trusted; its original raw
                # arrays remain in the identity-bearing partial directory.
                continue
            for k in range(62):
                path=folder/f'candidate-{k:03d}.npz'
                if not valid_candidate(path,actions[k]):continue
                if recorded:assert sha(path)==recorded[k]
                if k in found:
                    with np.load(found[k]) as left,np.load(path) as right:
                        assert set(left.files)==set(right.files)
                        for key in left.files:
                            x,y=left[key],right[key]
                            assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(sid,k,key,'Conflicting v2 copies')
                else:found[k]=path
    return found


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--old',type=Path,nargs='+',required=True)
    p.add_argument('--merge-only',action='store_true')
    for key in ('output','bank','dataset','selection','release'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,required=True)
    a=p.parse_args();protocol=a.output/'protocol.json'
    for old in a.old:assert protocol.read_bytes()==(old/'protocol.json').read_bytes()
    cfg=json.loads(protocol.read_text())
    for name,digest in cfg['source_hashes'].items():assert sha(a.release/name)==digest
    assert sha(a.selection)==cfg['selection_sha256']
    dest=a.output/f'worker-{a.shard:02d}';dest.mkdir(exist_ok=True)
    attempt=a.output/'attempts'/dest.name/uuid.uuid4().hex;attempt.mkdir(parents=True,exist_ok=False)
    (attempt/'recovery-identity.json').write_text(json.dumps(dict(protocol_sha256=sha(protocol),
        recovery_script_sha256=sha(Path(__file__)),old_roots=list(map(str,a.old)),shard=a.shard,shards=a.shards),indent=2))
    ids=json.loads(a.selection.read_text())['all_scene_ids'][a.shard::a.shards]
    deadline=datetime.datetime(2026,10,14,11,tzinfo=datetime.timezone.utc)
    reused_total=0;replayed_total=0
    for sid in ids:
        captures=[x for x in (a.bank/f'scene-{sid:03d}').glob('capture-*') if (x/'result.json').exists() and json.loads((x/'result.json').read_text()).get('completed')]
        assert len(captures)==1;capture=captures[0]
        origin=next(x for x in cfg['inputs'] if x['scene']==sid)
        assert sha(capture/'candidate_actions.npy')==origin['actions_sha256']
        assert sha(capture/'config.json')==origin['config_sha256']
        actions=np.load(capture/'candidate_actions.npy',allow_pickle=False)[0]
        bankcfg=json.loads((capture/'config.json').read_text())
        valid=available_candidates([a.output]+a.old,sid,actions,sha(protocol),cfg['source_hashes'],sha(capture/'candidate_actions.npy'))
        missing=[k for k in range(62) if k not in valid]
        missing_output=attempt/f'scene-{sid:03d}'
        if a.merge_only and missing:raise RuntimeError(f'Merge-only cannot replay scene {sid}: missing {missing}')
        if missing:
            seconds=int((deadline-datetime.datetime.now(datetime.timezone.utc)).total_seconds())
            if seconds<=0:raise RuntimeError('Deadline reached; no replay started')
            command=['timeout','--signal=TERM',str(seconds),sys.executable,str(a.release/'replay_cube_v2.py'),
                '--bank',str(a.bank),'--dataset',str(a.dataset),'--selection',str(a.selection),
                '--protocol',str(protocol),'--scene-ids',str(sid),'--candidate-indices',*map(str,missing),
                '--output',str(missing_output)]
            subprocess.run(command,check=True)
            new=missing_output/f'scene-{sid:03d}'
            assert json.loads((new/'result.json').read_text())['completed']
            for k in missing:
                path=new/f'candidate-{k:03d}.npz';assert valid_candidate(path,actions[k]);valid[k]=path
        folder=dest/f'scene-{sid:03d}'
        if (folder/'result.json').exists():
            assert not missing and json.loads((folder/'result.json').read_text())['completed']
            reused_total+=62
            continue
        # Publish a scene only once all 62 complete candidate files and its
        # manifest exist; interruption cannot expose a half-written scene.
        staged=attempt/f'ready-scene-{sid:03d}';staged.mkdir()
        rows=[]
        for k in range(62):
            source=valid[k];target=staged/source.name;os.link(source,target)
            with np.load(target,allow_pickle=False) as z:
                rows.append(dict(index=k,name=bankcfg['candidates'][k],sha256=sha(target),
                    terminal_success=bool(z['success'][-1]),terminal_distance_m=float(z['distance_m'][-1]),
                    recovery_source=str(source),reused=k not in missing))
        (staged/'result.json').write_text(json.dumps(dict(completed=True,scene=sid,row=bankcfg['scenes'][0]['row'],
            action_sha256=sha(capture/'candidate_actions.npy'),candidates=rows),indent=2))
        staged.rename(folder)
        reused_total+=62-len(missing);replayed_total+=len(missing)
        print('COMPLETE',sid,'reused',62-len(missing),'replayed',len(missing),flush=True)
    result=dict(completed=True,scenes=ids,reused=reused_total,replayed=replayed_total)
    (attempt/'result.json').write_text(json.dumps(result))
    if not (dest/'result.json').exists():
        (dest/'result.json').write_text(json.dumps(result))


if __name__=='__main__':main()
