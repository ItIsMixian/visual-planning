"""Export fixed channel sketches retaining fine spatial layout; dev193 only."""
import concurrent.futures
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np

ROOT = Path.cwd()
OUT = ROOT / 'runs/cube-state-spatial-export-001'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def work(sid):
    name = f'scene-{sid:03d}'
    old = ROOT/'runs/cube-state-readout-export-001'/name
    meta = json.loads((old/'identity.json').read_text())
    assert sha(old/'paired.npz') == meta['paired_sha256']
    with np.load(old/'paired.npz') as z:
        arrays = {k: z[k].copy() for k in ['xyz', 'initial_xyz']}
    q, _ = np.linalg.qr(np.random.default_rng(20261113).normal(size=(384, 16)))
    for domain, bank, filename in [('E','cube-score-intervention-jepa-001','original_features.npz'), ('P','cube-predicted-region-001','predicted_features.npz')]:
        src = ROOT/'runs'/bank/name/filename
        assert sha(src) == meta['feature_sources'][domain]
        with np.load(src) as z:
            f = z['features'][1:, 0].astype(np.float64)
            assert f.shape == (62,16,16,384)
            proj = f @ q
            arrays[domain+'_proj16'] = proj.reshape(62,-1).astype(np.float32)
            arrays[domain+'_proj2'] = proj.reshape(62,2,8,2,8,16).mean((2,4)).reshape(62,-1).astype(np.float32)
    dest = OUT/name
    dest.mkdir()
    np.savez_compressed(dest/'paired.npz', **arrays)
    meta['previous_paired_sha256'] = meta['paired_sha256']
    meta['paired_sha256'] = sha(dest/'paired.npz')
    meta['projection_sha256'] = hashlib.sha256(q.tobytes()).hexdigest()
    (dest/'identity.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=False)
    ids = sorted(int(p.name.split('-')[1]) for p in (ROOT/'runs/cube-state-readout-export-001').glob('scene-*'))
    assert len(ids) == 193
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(work, ids), 1):
            if i % 40 == 0:
                print('EXPORTED',i,flush=True)
    (OUT/'manifest.json').write_text(json.dumps({'completed':True,'scenes':193,'script_sha256':sha(Path(__file__)),'projection_seed':20261113,'sealed_access':False}))
    archive = Path.home() / 'cube-state-spatial-export-001.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file():
                z.write(p,str(p.relative_to(OUT)))
    print('ARCHIVE',archive.stat().st_size,sha(archive),flush=True)
