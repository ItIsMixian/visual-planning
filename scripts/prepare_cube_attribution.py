"""Freeze all 193 candidate banks before any attribution outcomes are measured."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def make_bank(replays, expert, ids):
    assert replays.shape == (len(ids), 6, 25, 5)
    perturb = []
    for j, scene in enumerate(ids):
        rng = np.random.default_rng(20261012 + int(scene))
        perturb.append([np.clip(replays[j, k % 6] + rng.normal(
            0, .15 if k < 4 else .35, (25, 5)), -1, 1) for k in range(8)])
    bank = np.concatenate([replays, np.zeros_like(expert)[:, None],
                           np.asarray(perturb, dtype=np.float32), expert[:, None]], axis=1)
    assert np.isfinite(bank).all() and (abs(bank) <= 1).all()
    return bank.astype(np.float32)


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ['root', 'reference', 'selection', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    import hdf5plugin
    import h5py
    digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    assert digest(a.selection) == '1a948b6a391319cde5cb680559d3fdaf6a63efe56fcd29425356e13d9722fb89'
    scenes = [s for s in json.loads(a.selection.read_text())['scenes'] if s['initial_goal_distance_m'] > .04]
    assert len(scenes) == len({s['episode'] for s in scenes}) == 193
    a.output.mkdir(parents=True, exist_ok=False)
    manifest = {'selection_sha256': digest(a.selection), 'scene_count': 193,
                'horizon': 25, 'seed_rule': '20261012 + cohort_scene', 'batches': []}
    names = [f'{arm}{seed}_replay' for arm in ['A', 'B'] for seed in [42,43,44]]
    names += ['zero'] + [f'perturb_{k}' for k in range(8)] + ['expert']
    with h5py.File(a.root/'data/lewm/ogbench/cube_single_expert.h5') as f:
        for start in range(0,193,10):
            expected = scenes[start:start+10]; refs=[]; actions=[]; hashes={}; traces=[]
            for arm in ['A','B']:
                for seed in [42,43,44]:
                    ref=a.reference/f'{arm}-seed{seed}'/f'batch-{start:03d}'
                    ss=json.loads((ref/'scenes.json').read_text())
                    assert [s['cohort_scene'] for s in ss] == [s['scene'] for s in expected]
                    assert json.loads((ref/'result.json').read_text())['completed']
                    for x,y in zip(ss,expected):
                        assert (x['row'],x['episode'],x['reset_seed']) == (y['row'],y['episode'],42+y['scene'])
                    sc=json.loads((ref/'scaler.json').read_text())
                    if refs: assert ss == refs[0] or all(
                        all(x[k]==y[k] for k in ['row','episode','start_step','reset_seed','cohort_scene'])
                        for x,y in zip(ss,refs[0]))
                    if refs: assert sc == scaler
                    scaler=sc; refs.append(ss)
                    actions.append(np.asarray(json.loads((ref/'actions.json').read_text()),dtype=np.float32)[:25].transpose(1,0,2))
                    traces.append(json.loads((ref/'success_trace.json').read_text())[:25])
                    for name in ['actions.json','scenes.json','scaler.json','success_trace.json']:
                        hashes[str((ref/name).relative_to(a.reference))]=digest(ref/name)
            selected=refs[0]; ids=[s['cohort_scene'] for s in selected]
            expert=np.stack([f['action'][s['row']:s['row']+25] for s in selected]).astype(np.float32)
            bank=make_bank(np.stack(actions,axis=1),expert,ids)
            dest=a.output/f'batch-{start:03d}';dest.mkdir()
            np.save(dest/'candidate_actions.npy',bank)
            config={'scene_ids':ids,'scenes':selected,'candidates':names,'scaler':scaler,
                    'source_hashes':hashes,'expected_replay_success_traces':traces,'horizons':[5,10,15,20,25],
                    'candidate_rule':'frozen retrospective replay library; expert privileged; B replay uses closed-loop observations; not deployable open-loop planning'}
            (dest/'config.json').write_text(json.dumps(config,indent=2))
            manifest['batches'].append({'name':dest.name,'config_sha256':digest(dest/'config.json'),
                                       'actions_sha256':digest(dest/'candidate_actions.npy')})
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('FROZEN',len(scenes),'scenes',len(names),'candidates',digest(a.output/'manifest.json'),flush=True)


if __name__=='__main__': main()
