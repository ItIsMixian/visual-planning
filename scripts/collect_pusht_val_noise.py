"""Balanced 21-demonstration x 10 inferred-noise confirmation collection.

Uses the audited DINO-WM dynamics replay helper. Raw frames remain lossless.
All attempts are retained; model outcomes never enter scene selection.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from collect_pusht_reconstructed import run_episode


def initial_success(s, g):
    angle = abs(float(np.arctan2(np.sin(s[4]-g[4]), np.cos(s[4]-g[4]))))
    return bool(np.linalg.norm(s[:4]-g[:4]) < 20 and angle < np.pi/9)


def collect_cell(cfg, source, output, cell):
    import h5py
    demo, level = divmod(cell, 10)
    folder = output / f'cell-{cell:03d}'
    folder.mkdir(exist_ok=False)
    attempts = []
    for attempt in range(cfg['max_attempts_per_cell']):
        index = cell + 210 * attempt
        trial = folder / f'attempt-{attempt:03d}'
        run_episode(cfg, source, index, trial, demo, level)
        with h5py.File(trial/'trajectory.h5') as f:
            n = int(f['ep_len'][0])
            rng = np.random.default_rng(np.random.SeedSequence([cfg['scene_seed'], cell, attempt]))
            start = int(rng.integers(0, n-25))
            success = initial_success(f['state'][start], f['state'][start+25])
        attempts.append(dict(attempt=attempt,seed_index=index,start=start,initial_success=success))
        (folder/'attempts.json').write_text(json.dumps(attempts,indent=2))
        if success:
            continue
        repeat = folder / 'repeat'
        run_episode(cfg, source, index, repeat, demo, level)
        with h5py.File(trial/'trajectory.h5') as x, h5py.File(repeat/'trajectory.h5') as y:
            checks = {k:bool(np.array_equal(x[k][:],y[k][:])) for k in ['state_full_precision','action_full_precision','state','action','proprio','pixels']}
        (folder/'repeatability.json').write_text(json.dumps(dict(passed=all(checks.values()),checks=checks)))
        assert all(checks.values()), ('RAW_REPEATABILITY_FAILURE',cell,checks)
        result = dict(completed=True,cell=cell,original_episode=demo,noise_level=level,
                      sigma=cfg['noise_sigmas'][level],start=start,attempt=attempt,
                      trajectory=str(trial/'trajectory.h5'),attempts=attempts,
                      config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest())
        (folder/'result.json').write_text(json.dumps(result,indent=2))
        return result
    raise RuntimeError(('No eligible scene after frozen attempt cap',cell,attempts))


def main():
    p=argparse.ArgumentParser(__doc__)
    for key in ['config','source','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--cell',type=int)
    a=p.parse_args();cfg=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=True)
    assert cfg['source_split']=='val' and cfg['frame_storage']=='lossless_npz'
    with np.load(a.source/'base_demonstrations.npz') as base:assert len(base['lengths'])==21
    cells=[a.cell] if a.cell is not None else range(a.shard,210,a.shards)
    for cell in cells:print(json.dumps(collect_cell(cfg,a.source,a.output,cell)),flush=True)


if __name__=='__main__':main()
