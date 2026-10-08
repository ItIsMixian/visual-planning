"""Real-data contract checks, not a planner performance benchmark."""
import hashlib
from pathlib import Path


def check_real_data(model, data_path, save):
    import hdf5plugin  # noqa: F401
    import h5py
    import numpy as np
    import torch
    from sklearn.preprocessing import StandardScaler
    from torchvision.transforms import v2
    from visual_planning.pusht_replay import episode_end_for_row

    rows = [0, 1000, 10000, 100000]
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    with h5py.File(data_path, 'r') as data:
        actions = data['action'][:]
        if actions.ndim != 2 or actions.shape[1] != 2:
            raise ValueError('Expected two-dimensional raw PushT actions')
        scaler = StandardScaler().fit(actions[~np.isnan(actions).any(axis=1)])
        if not np.isfinite(scaler.mean_).all() or not np.isfinite(scaler.scale_).all():
            raise ValueError('Invalid action statistics')
        offsets, lengths = data['ep_offset'][:], data['ep_len'][:]
        pixels, goals, candidates = [], [], []
        for row in rows:
            if row + 25 >= episode_end_for_row(row, offsets, lengths):
                raise ValueError(f'Goal crosses episode at row {row}')
            pixels.append(data['pixels'][row])
            goals.append(data['pixels'][row + 25])
            raw = actions[row:row + 25]
            norm = scaler.transform(raw)
            np.testing.assert_allclose(scaler.inverse_transform(norm), raw, atol=1e-4, rtol=1e-6)
            # Ordered x,y pairs for each of five consecutive steps, then five blocks.
            block = norm.reshape(5, 10)
            np.testing.assert_array_equal(block.reshape(25, 2), norm)
            candidates.append(np.stack([block, norm[::-1].copy().reshape(5, 10), np.zeros_like(block), block]))
        data_shape = list(data['pixels'].shape)
    raw_images = np.stack(pixels + goals)
    if raw_images.dtype != np.uint8 or raw_images.shape[1:] != (224, 224, 3):
        raise ValueError('Expected uint8 RGB 224x224 images')
    image_tensor = torch.from_numpy(raw_images).permute(0, 3, 1, 2)
    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                            v2.Normalize(mean=mean, std=std), v2.Resize(224)])
    images = torch.stack([transform(x) for x in image_tensor])
    manual = (image_tensor.float() / 255 - torch.tensor(mean)[None, :, None, None]) / torch.tensor(std)[None, :, None, None]
    torch.testing.assert_close(images, manual, rtol=1e-6, atol=1e-6)
    batch = len(rows)
    bank = torch.from_numpy(np.stack(candidates)).float()
    def info(indices, samples):
        return {'pixels': images[indices, None, None].expand(-1, samples, -1, -1, -1, -1).clone(),
                'goal': images[[i + batch for i in indices], None, None].expand(-1, samples, -1, -1, -1, -1).clone(),
                'action': torch.zeros(len(indices), samples, 1, 10)}
    with torch.inference_mode():
        current = info(list(range(batch)), 4)
        costs = model.get_cost(current, bank)
        if costs.shape != (batch, 4) or not torch.isfinite(costs).all():
            raise ValueError('Invalid candidate costs')
        rollout = current['predicted_emb']
        if rollout.shape != (batch, 4, 6, 192) or not torch.isfinite(rollout).all():
            raise ValueError('Invalid five-step rollout')
        goal_emb = model.encode({'pixels': images[batch:, None]})['emb'][:, -1]
        manual_cost = ((rollout[:, :, -1] - goal_emb[:, None]) ** 2).sum(-1)
        torch.testing.assert_close(costs, manual_cost, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(costs[:, 0], costs[:, 3], rtol=1e-5, atol=1e-5)
        independent = torch.stack([torch.stack([model.get_cost(info([i], 1), bank[i:i+1, j:j+1])[0, 0]
                                   for j in range(4)]) for i in range(batch)])
        torch.testing.assert_close(costs, independent, rtol=1e-5, atol=1e-4)
        order = [2, 0, 3, 1]
        permuted = model.get_cost(info(list(range(batch)), 4), bank[:, order])
        torch.testing.assert_close(permuted, costs[:, order], rtol=1e-5, atol=1e-4)
    save('preprocessing.json', {'rows': rows, 'goal_offset': 25, 'action_block': 5, 'horizon': 5,
        'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(), 'variance': scaler.var_.tolist(),
        'fit_count': int(scaler.n_samples_seen_), 'fit_scope': 'all action rows without NaN, matching legacy eval',
        'action_bytes_sha256': hashlib.sha256(actions.tobytes()).hexdigest(),
        'image_mean': mean, 'image_std': std, 'data_pixels_shape': data_shape,
        'data_file_bytes': Path(data_path).stat().st_size,
        'selected_image_bytes_sha256': hashlib.sha256(raw_images.tobytes()).hexdigest(),
        'candidate_order': ['recorded', 'time_reversed', 'dataset_mean', 'recorded_duplicate']})
    return {'passed': True, 'rows': rows, 'costs': costs.tolist(), 'rollout_shape': list(rollout.shape),
            'batch_vs_single_max_abs': float((costs - independent).abs().max()),
            'manual_cost_max_abs': float((costs - manual_cost).abs().max()),
            'image_transform_max_abs': float((images - manual).abs().max()),
            'scope': 'Recorded image/action contract and cost invariance only; no simulator outcomes or CEM optimization.'}
