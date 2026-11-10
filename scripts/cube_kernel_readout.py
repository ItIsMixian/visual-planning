"""Grouped nested-CV nonlinear state readout; no predictor training."""
import argparse
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.kernel_approximation import Nystroem
from cube_state_readout import load, fold_ids, ridge_family, predict, metrics


def fit_map(x, factor, count, seed):
    flat = x.reshape(-1, x.shape[-1])
    mean = flat.mean(0)
    scale = np.sqrt(np.mean((flat - mean)**2, axis=0))
    scale[scale < 1e-12] = 1
    mapping = Nystroem(kernel='rbf', gamma=factor / x.shape[-1],
                      n_components=min(count, len(flat)), random_state=seed)
    mapping.fit((flat - mean) / scale)
    return mean, scale, mapping


def transform(x, fitted, include_linear=False):
    mean, scale, mapping = fitted
    phi = mapping.transform((x.reshape(-1, x.shape[-1]) - mean) / scale)
    phi = phi.reshape(x.shape[0], x.shape[1], -1)
    if include_linear:
        raw = (x - mean) / scale
        phi = np.concatenate([raw, phi], axis=-1)
    return phi - phi.mean(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(__doc__)
    for k in ('data', 'protocol', 'output'):
        ap.add_argument('--' + k, type=Path, required=True)
    ap.add_argument('--feature', default='spatial2')
    ap.add_argument('--domain', choices=['E', 'P'], required=True)
    a = ap.parse_args()
    cfg = json.loads(a.protocol.read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    d, ids, episodes, hashes = load(a.data, a.feature)
    x = d[a.domain]
    y = d['xyz'] - d['xyz'].mean(1, keepdims=True)
    folds = fold_ids(episodes, 5, cfg['outer_seed'])
    predictions = np.zeros_like(y)
    decisions = []
    for f in range(5):
        train, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        inner = fold_ids(episodes[train], 3, cfg['inner_seed_base'] + f)
        losses = np.zeros((len(train), len(cfg['gamma_factors']), len(cfg['ridge_grid'])))
        for g in range(3):
            ti, vi = train[inner != g], train[inner == g]
            for j, factor in enumerate(cfg['gamma_factors']):
                mapping = fit_map(x[ti], factor, cfg['landmarks'], cfg['kernel_seed'] + 10*f+g)
                zt, zv = transform(x[ti], mapping, cfg.get('include_linear', False)), transform(x[vi], mapping, cfg.get('include_linear', False))
                models = ridge_family(zt.reshape(-1, zt.shape[-1]), y[ti].reshape(-1, 3), cfg['ridge_grid'])
                for k, model in enumerate(models):
                    pred = predict(zv, model)
                    pred -= pred.mean(1, keepdims=True)
                    losses[inner == g, j, k] = np.square(pred-y[vi]).mean((1, 2))
        j, k = np.unravel_index(np.argmin(losses.mean(0)), losses.shape[1:])
        mapping = fit_map(x[train], cfg['gamma_factors'][j], cfg['landmarks'], cfg['kernel_seed']+10*f+9)
        zt, zv = transform(x[train], mapping, cfg.get('include_linear', False)), transform(x[test], mapping, cfg.get('include_linear', False))
        model = ridge_family(zt.reshape(-1, zt.shape[-1]), y[train].reshape(-1, 3), [cfg['ridge_grid'][k]])[0]
        pred = predict(zv, model)
        predictions[test] = pred-pred.mean(1, keepdims=True)
        np.savez_compressed(a.output/f'fold-{f}.npz', **model,
                            input_mean=mapping[0], input_scale=mapping[1],
                            landmarks=mapping[2].components_, kernel_normalization=mapping[2].normalization_,
                            gamma=mapping[2].gamma, train_episode=episodes[train], test_episode=episodes[test])
        decisions.append(dict(fold=f, factor=cfg['gamma_factors'][j], penalty=cfg['ridge_grid'][k], validation_mse=losses.mean(0).tolist()))
        print(a.feature, a.domain, f, 'complete', flush=True)
    ix = np.random.default_rng(cfg['bootstrap_seed']).integers(0, len(ids), (cfg['bootstrap'], len(ids)))
    errors = np.linalg.norm(predictions-y, axis=-1).mean(1)
    zero = np.linalg.norm(y, axis=-1).mean(1)
    delta = errors-zero
    np.savez_compressed(a.output/'predictions.npz', prediction=predictions, target=y, scene=ids, episode=episodes, fold=folds)
    result = dict(completed=True, feature=a.feature, domain=a.domain, include_linear=cfg.get('include_linear',False), decisions=decisions,
                  metrics=metrics(predictions, y, ix), zero_mean_error_m=float(zero.mean()),
                  minus_zero_m=float(delta.mean()), minus_zero_ci95_m=np.quantile(delta[ix].mean(1), [.025, .975]).tolist(),
                  input_hashes=hashes, protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  git_status=subprocess.check_output(['git','status','--porcelain'],text=True),
                  completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (a.output/'result.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
