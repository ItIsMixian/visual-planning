"""Recompute paired readout contrasts and verify saved held-out predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(__doc__)
    for name in ('real_fit', 'predicted_fit', 'data', 'output'):
        ap.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    ap.add_argument('--centered', action='store_true')
    a = ap.parse_args()
    assert not a.output.exists()
    results = {}
    for feature in ('spatial2', 'global'):
        with np.load(a.real_fit / f'{feature}-predictions.npz') as z:
            old = {k: z[k].copy() for k in z.files}
        with np.load(a.predicted_fit / f'{feature}-predictions.npz') as z:
            new = {k: z[k].copy() for k in z.files}
        for key in ('scene', 'episode', 'fold', 'target', 'persistence', 'mean'):
            np.testing.assert_array_equal(old[key], new[key])
        assert len(np.unique(new['episode'])) == 193
        x = []
        for sid in new['scene']:
            folder = a.data / f'scene-{sid:03d}'
            meta = json.loads((folder / 'identity.json').read_text())
            assert hashlib.sha256((folder / 'paired.npz').read_bytes()).hexdigest() == meta['paired_sha256']
            with np.load(folder / 'paired.npz') as z:
                x.append(z['P_' + feature].astype(np.float64))
        x = np.stack(x)
        if a.centered:
            x = x - x.mean(1, keepdims=True)
        for fold in range(5):
            test = new['fold'] == fold
            with np.load(a.predicted_fit / f'{feature}-fold-{fold}.npz') as m:
                assert set(m['train_episode']).isdisjoint(m['test_episode'])
                assert set(m['test_episode']) == set(new['episode'][test])
                np.testing.assert_allclose(x[~test].reshape(-1, x.shape[-1]).mean(0), m['mean'], rtol=0, atol=1e-12)
                reconstructed = ((x[test] - m['mean']) / m['scale']) @ m['weights'] + m['ymean']
                np.testing.assert_allclose(reconstructed, new['P'][test], rtol=0, atol=1e-10)
        target = new['target']
        predictions = {'Efit_E': old['E'], 'Efit_P': old['P'], 'Pfit_P': new['P'], 'Pfit_E': new['E'], 'persistence': new['persistence']}
        ix = np.random.default_rng(20261111).integers(0, 193, (10000, 193))
        metrics = {}
        errors = {}
        centered = {}
        for name, pred in predictions.items():
            residual = pred - target
            errors[name] = np.linalg.norm(residual, axis=-1).mean(1)
            centered[name] = np.linalg.norm(residual - residual.mean(1, keepdims=True), axis=-1).mean(1)
            metrics[name] = {'mean_error_m': float(errors[name].mean()), 'centered_error_m': float(centered[name].mean()), 'axis_mae_m': np.abs(residual).mean((0, 1)).tolist(), 'axis_bias_m': residual.mean((0, 1)).tolist()}
        contrasts = {}
        for first, second in [('Pfit_P', 'Efit_P'), ('Pfit_P', 'Efit_E'), ('Pfit_P', 'persistence')]:
            entry = {}
            for label, values in [('absolute', errors), ('within_scene_centered', centered)]:
                delta = values[first] - values[second]
                entry[label] = {'difference_m': float(delta.mean()), 'ci95_m': np.quantile(delta[ix].mean(1), [.025, .975]).tolist(), 'scenes_better': int((delta < 0).sum()), 'scenes_worse': int((delta > 0).sum())}
            contrasts[first + '_minus_' + second] = entry
        results[feature] = {'metrics': metrics, 'paired_contrasts': contrasts, 'saved_prediction_reconstruction_passed': True}
    a.output.write_text(json.dumps({'passed': True, 'scenes': 193, 'candidates': 11966, 'features': results}, indent=2))


if __name__ == '__main__':
    main()
