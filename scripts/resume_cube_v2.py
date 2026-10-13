"""Recover only missing Cube v2 candidates into a new, fully paired bank.

The frozen replayer is invoked unchanged. Valid old arrays are linked into the
new bank; old outputs, including incomplete/corrupt files, are never altered.
"""
import argparse,datetime,hashlib,json,os,subprocess,sys,zipfile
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


def main():
    p=argparse.ArgumentParser(__doc__)
    for key in ('old','output','bank','dataset','selection','release'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,required=True)
    a=p.parse_args();protocol=a.output/'protocol.json'
    assert protocol.read_bytes()==(a.old/'protocol.json').read_bytes()
    cfg=json.loads(protocol.read_text())
    for name,digest in cfg['source_hashes'].items():assert sha(a.release/name)==digest
    assert sha(a.selection)==cfg['selection_sha256']
    dest=a.output/f'worker-{a.shard:02d}';dest.mkdir(exist_ok=False)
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
        old_matches=list(a.old.glob(f'worker-*/scene-{sid:03d}'));assert len(old_matches)<=1
        old=old_matches[0] if old_matches else None
        if old:
            identity=json.loads((old.parent/'identity.json').read_text())
            assert identity['protocol_sha256']==sha(protocol) and identity['source_hashes']==cfg['source_hashes']
        valid={k:old/f'candidate-{k:03d}.npz' for k in range(62) if old and valid_candidate(old/f'candidate-{k:03d}.npz',actions[k])}
        missing=[k for k in range(62) if k not in valid]
        missing_output=a.output/'partials'/f'scene-{sid:03d}'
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
        folder=dest/f'scene-{sid:03d}';folder.mkdir()
        rows=[]
        for k in range(62):
            source=valid[k];target=folder/source.name;os.link(source,target)
            with np.load(target,allow_pickle=False) as z:
                rows.append(dict(index=k,name=bankcfg['candidates'][k],sha256=sha(target),
                    terminal_success=bool(z['success'][-1]),terminal_distance_m=float(z['distance_m'][-1]),
                    recovery_source=str(source),reused=k not in missing))
        (folder/'result.json').write_text(json.dumps(dict(completed=True,scene=sid,row=bankcfg['scenes'][0]['row'],
            action_sha256=sha(capture/'candidate_actions.npy'),candidates=rows),indent=2))
        reused_total+=62-len(missing);replayed_total+=len(missing)
        print('COMPLETE',sid,'reused',62-len(missing),'replayed',len(missing),flush=True)
    (dest/'result.json').write_text(json.dumps(dict(completed=True,scenes=ids,reused=reused_total,replayed=replayed_total)))


if __name__=='__main__':main()
