"""Export fixed diagnostic banks, then publish verified shards to a private HF dataset.

This never generates candidates, replays dynamics, or changes scientific protocols.
The exported source windows retain original HDF field names and rows in provenance.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tarfile

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def portable_array(value):
    """Represent HDF variable-length text without pickle, preserving every value."""
    a=np.asarray(value)
    if not a.dtype.hasobject:
        return a
    items=list(a.flat)
    if all(isinstance(x,bytes) for x in items):
        result=np.asarray(items,dtype=f'S{max(1,max(map(len,items),default=0))}').reshape(a.shape)
    elif all(isinstance(x,str) for x in items):
        result=np.asarray(items,dtype=f'U{max(1,max(map(len,items),default=0))}').reshape(a.shape)
    else:
        raise ValueError('Unsupported non-text object field; refusing pickle export')
    assert result.tolist()==a.tolist(), 'Text conversion must be lossless'
    return result


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


def scenes(bank):
    found = {}
    # Only canonical published scenes, never interrupted attempts.
    for pattern in ('worker-*/scene-*/result.json', 'node-*/worker-*/scene-*/result.json'):
        for p in bank.glob(pattern):
            d = json.loads(p.read_text())
            assert d['completed'], p
            sid = int(d['scene'])
            assert sid not in found, ('duplicate scene', sid)
            found[sid] = (p.parent, d)
    return found


def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        assert sha(src) == sha(dst), ('existing export differs', dst)
    else:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)


def export(root, config, output, reuse=None):
    import hdf5plugin  # noqa: F401: registers source HDF compression filters
    import h5py
    identity = {'config_sha256': sha(config), 'script_sha256': sha(__file__)}
    output.mkdir(parents=True, exist_ok=True)
    marker = output / 'identity.json'
    if marker.exists():
        assert json.loads(marker.read_text()) == identity
    else:
        write(marker, identity)
    cfg = json.loads(config.read_text())
    catalog = {'release': cfg['release'], 'complete': False, 'cohorts': [], **identity}
    prior={}
    if reuse:
        previous=json.loads((reuse/'inventory.json').read_text())
        assert previous['config_sha256']==sha(config)
        prior={c['name']:c for c in previous['cohorts']}
    for spec in cfg['cohorts']:
        name = spec['name']
        if name in prior:
            cohort=prior[name]
            assert cohort['scene_count']==spec['scenes']
            assert cohort['protocol_sha256']==sha(root/spec['protocol'])
            for shard in cohort['shards']:
                src=reuse/'release'/shard['path']
                assert src.stat().st_size==shard['bytes'] and sha(src)==shard['sha256']
                copy_file(src,output/'release'/shard['path'])
            folder=Path(cfg['release'])/name
            for filename in ['protocol.json','manifest.json']+(['selection.json'] if spec['selection'] else []):
                copy_file(reuse/'release'/folder/filename,output/'release'/folder/filename)
            catalog['cohorts'].append(cohort)
            write(output/'inventory.json',catalog)
            print('REUSED_VERIFIED',name,len(cohort['scenes']),flush=True)
            continue
        target = output / 'payload' / name
        protocol = root / spec['protocol']
        pcfg = json.loads(protocol.read_text())
        selection = json.loads((root / spec['selection']).read_text()) if spec['selection'] else pcfg
        expected = {int(s['scene']): s for s in selection['scenes']}
        ids = set(selection.get('all_scene_ids', expected))
        expected = {i: expected[i] for i in ids}
        found = scenes(root / spec['bank'])
        assert len(found) == spec['scenes'] and set(found) == ids, (name, len(found), len(ids))
        source = root / spec['dataset'] if spec['dataset'] else Path(pcfg['dataset'])
        if not source.is_absolute():
            source = root / source
        copy_file(protocol, target / 'protocol.json')
        if spec['selection']:
            copy_file(root / spec['selection'], target / 'selection.json')
        cohort = {'name': name, 'scene_count': len(found), 'candidate_count': len(found) * 62,
                  'protocol_sha256': sha(protocol), 'kind': spec['kind'],
                  'source_dataset_basename': source.name, 'source_dataset_bytes': source.stat().st_size,
                  'source_window_offsets': list(range(26)), 'goal_offset': 25, 'scenes': [], 'shards': []}
        with h5py.File(source, 'r', swmr=True) as f:
            count = len(f['pixels'])
            fields = [k for k in f if isinstance(f[k], h5py.Dataset) and f[k].ndim and len(f[k]) == count]
            for sid in sorted(found):
                folder, result = found[sid]
                row = int(result['row'])
                assert row == int(expected[sid]['row']) and row + 25 < count
                dest = target / 'scenes' / f'{sid:06d}'
                dest.mkdir(parents=True, exist_ok=True)
                snapshots = dest / 'source_window.npz'
                if not snapshots.exists():
                    tmp = dest / 'source_window.tmp.npz'
                    np.savez_compressed(tmp, **{k: portable_array(f[k][row:row+26]) for k in fields})
                    os.replace(tmp, snapshots)
                with np.load(snapshots, allow_pickle=False) as z:
                    assert set(z.files) == set(fields)
                    for k in fields:
                        np.testing.assert_array_equal(z[k], f[k][row:row+26])
                write(dest / 'source.json', {'scene': sid, 'original_row': row,
                      'selection_record': expected[sid], 'window_offsets': list(range(26)),
                      'initial_index': 0, 'goal_index': 25, 'source_fields': fields,
                      'source_dtypes': {k:str(f[k].dtype) for k in fields},
                      'text_storage': 'HDF variable-length text converted losslessly to fixed-width NumPy text; no pickle',
                      'source_dataset_basename': source.name})
                if spec['kind'] == 'cube_v2':
                    captures = [p for p in (root / spec['capture'] / f'scene-{sid:03d}').glob('capture-*')
                                if (p/'result.json').exists() and json.loads((p/'result.json').read_text()).get('completed')]
                    assert len(captures) == 1
                    cap = captures[0]
                    actions = np.load(cap/'candidate_actions.npy', allow_pickle=False)[0]
                    assert actions.shape[0] == 62
                    if not (dest/'actions.npy').exists():
                        np.save(dest/'actions.npy', actions)
                    else:
                        np.testing.assert_array_equal(np.load(dest/'actions.npy'), actions)
                    assert sha(cap/'candidate_actions.npy') == result['action_sha256']
                    copy_file(cap/'config.json', dest/'candidate_config.json')
                    assert sorted(c['index'] for c in result['candidates']) == list(range(62))
                    for c in result['candidates']:
                        p = folder / f"candidate-{c['index']:03d}.npz"
                        assert sha(p) == c['sha256']
                        with np.load(p, allow_pickle=False) as z:
                            np.testing.assert_array_equal(z['actions'], actions[c['index']])
                            assert z['pixels'].shape == (25,224,224,3) and z['proprio'].shape == (25,19)
                            assert bool(z['success'][-1]) == c['terminal_success']
                        copy_file(p, dest/'replay'/p.name)
                    copy_file(folder/'result.json', dest/'replay/result.json')
                else:
                    actions = np.load(folder/'actions.npy', allow_pickle=False)
                    assert actions.shape == (62,25,2)
                    bankmeta = json.loads((folder/'bank.json').read_text())
                    assert sha(folder/'actions.npy') == bankmeta['sha256']
                    with np.load(folder/'replay_pixels.npz', allow_pickle=False) as z:
                        assert z['pixels'].shape[:2] == (62,5) and z['pixels'].dtype == np.uint8
                    with np.load(folder/'features.npz', allow_pickle=False) as z:
                        assert z['states'].shape[:2] == (62,25)
                    assert len(result['physical']) == 62 and all(len(v)==25 for v in result['physical'])
                    for n in ('actions.npy','replay_pixels.npz','features.npz','result.json','bank.json'):
                        copy_file(folder/n, dest/n)
                entries = {p.relative_to(target).as_posix(): {'sha256': sha(p), 'bytes': p.stat().st_size}
                           for p in dest.rglob('*') if p.is_file()}
                cohort['scenes'].append({'scene': sid, 'original_row': row, 'files': entries})
        shardroot = output/'release'/cfg['release']/name
        shardroot.mkdir(parents=True, exist_ok=True)
        for start in range(0,len(cohort['scenes']),cfg['scenes_per_shard']):
            records = cohort['scenes'][start:start+cfg['scenes_per_shard']]
            part = shardroot/f"part-{start//cfg['scenes_per_shard']:04d}.tar"
            if not part.exists():
                temp = part.with_suffix('.tar.tmp')
                with tarfile.open(temp, 'w') as tar:
                    for rec in records:
                        for rel in sorted(rec['files']):
                            tar.add(target/rel, arcname=f'{name}/{rel}', recursive=False)
                os.replace(temp,part)
            with tarfile.open(part) as tar:
                expected_files = {f'{name}/{n}':v for rec in records for n,v in rec['files'].items()}
                assert set(tar.getnames()) == set(expected_files)
                for member in tar:
                    data = tar.extractfile(member)
                    h = hashlib.sha256()
                    for chunk in iter(lambda:data.read(8*1024*1024),b''):h.update(chunk)
                    assert h.hexdigest() == expected_files[member.name]['sha256']
            cohort['shards'].append({'path': part.relative_to(output/'release').as_posix(),
                                    'bytes':part.stat().st_size,'sha256':sha(part),
                                    'scene_ids':[v['scene'] for v in records]})
        copy_file(protocol,shardroot/'protocol.json')
        if spec['selection']:copy_file(root/spec['selection'],shardroot/'selection.json')
        write(shardroot/'manifest.json',cohort)
        catalog['cohorts'].append(cohort)
        write(output/'inventory.json',catalog)
        print('EXPORTED',name,len(found),sum(x['bytes'] for x in cohort['shards']),flush=True)
    catalog['complete'] = True
    write(output/'release'/cfg['release']/'catalog.json',catalog)
    write(output/'inventory.json',catalog)
    return cfg,catalog


def publish(config, output):
    from huggingface_hub import HfApi, hf_hub_download
    cfg=json.loads(config.read_text());api=HfApi();repo=cfg['repo_id']
    assert api.repo_info(repo,repo_type='dataset').private, 'Refuse to publish to public repo'
    assert json.loads((output/'inventory.json').read_text())['complete']
    files=sorted((p for p in (output/'release').rglob('*') if p.is_file()),
                 key=lambda p:(p.name=='catalog.json',p.as_posix()))
    receipts=output/'upload_receipts.json'
    done=json.loads(receipts.read_text()) if receipts.exists() else {}
    for p in files:
        rel=p.relative_to(output/'release').as_posix();digest=sha(p)
        if rel in done:
            assert done[rel]['sha256']==digest
            continue
        commit=api.upload_file(path_or_fileobj=str(p),path_in_repo=rel,repo_id=repo,repo_type='dataset',
                               commit_message='Publish fixed diagnostic data shard')
        done[rel]={'sha256':digest,'bytes':p.stat().st_size,'commit':commit.oid}
        write(receipts,done);print('UPLOADED',rel,flush=True)
    info=api.repo_info(repo,repo_type='dataset',files_metadata=True);assert info.private
    remote={s.rfilename:s for s in info.siblings}
    for rel,record in done.items():
        s=remote[rel];assert s.size==record['bytes']
        if s.lfs:
            digest=s.lfs.sha256 if hasattr(s.lfs,'sha256') else s.lfs['sha256']
            assert digest==record['sha256']
        else:
            p=hf_hub_download(repo,rel,repo_type='dataset',revision=info.sha)
            assert sha(p)==record['sha256']
    write(output/'publication.json',{'complete':True,'repo_id':repo,'private':True,
          'revision':info.sha,'files':done,'verification':'Remote sizes and LFS SHA256; small files downloaded and hashed'})


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--upload',action='store_true')
    p.add_argument('--reuse-export',type=Path)
    a=p.parse_args();export(a.root,a.config,a.output,a.reuse_export)
    if a.upload:publish(a.config,a.output)


if __name__=='__main__':main()
