"""Small CPU check through the installed SWM policy, CEM and dataset evaluator."""
import hashlib
import inspect
import warnings
from pathlib import Path


def check_closed_loop(model, data_path, save, overrides=None):
    import numpy as np
    import torch
    import stable_worldmodel as swm
    from sklearn.preprocessing import StandardScaler
    from torchvision.transforms import v2

    cfg = dict(seed=42, num_eval=2, historical_selection_count=50,
               num_samples=32, cem_steps=3, topk=8, horizon=5,
               receding_horizon=5, action_block=5, goal_offset_steps=25,
               eval_budget=50, device='cpu', reset='native dataset evaluator; no hidden-velocity completion')
    if overrides:
        allowed = {'num_eval', 'num_samples', 'cem_steps', 'topk'}
        if set(overrides) - allowed:
            raise ValueError('Unsupported evaluation overrides')
        cfg.update(overrides)
    n = cfg['num_eval']
    if not (1 <= n <= 50 and 2 <= cfg['topk'] <= cfg['num_samples'] and cfg['cem_steps'] >= 1):
        raise ValueError('Invalid evaluation budget')
    save('closed_loop_config.json', cfg)
    dataset = swm.data.HDF5Dataset(data_path.stem, cache_dir=data_path.parent,
                                  keys_to_cache=['action', 'proprio', 'state'])
    ep_key = 'episode_idx' if 'episode_idx' in dataset.column_names else 'ep_idx'
    ep = dataset.get_col_data(ep_key).reshape(-1)
    steps = dataset.get_col_data('step_idx').reshape(-1)
    episodes, inverse = np.unique(ep, return_inverse=True)
    max_step = np.full(len(episodes), -1, dtype=np.int64)
    np.maximum.at(max_step, inverse, steps.astype(np.int64))
    valid = np.flatnonzero(steps <= max_step[inverse] - cfg['goal_offset_steps'])
    selected = np.sort(valid[np.random.default_rng(42).choice(len(valid) - 1, size=50, replace=False)])
    selected_small = selected[:n]
    save('selection.json', {'rule': 'legacy rng.choice(len(valid)-1), sort rows; take configured prefix of full 50',
         'valid_count': len(valid), 'rows': selected.tolist(), 'episodes': ep[selected].tolist(),
         'start_steps': steps[selected].tolist(), 'smoke_rows': selected_small.tolist()})
    processors = {}
    for key in ['action', 'proprio', 'state']:
        values = dataset.get_col_data(key)
        processors[key] = StandardScaler().fit(values[~np.isnan(values).any(axis=1)])
        if key != 'action':
            processors['goal_' + key] = processors[key]
    save('closed_loop_scalers.json', {k: {'mean': v.mean_.tolist(), 'scale': v.scale_.tolist(),
         'fit_count': int(v.n_samples_seen_)} for k, v in processors.items()})
    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225]), v2.Resize(224)])
    solves, actions = [], []
    class CheckedCEM(swm.solver.CEMSolver):
        def solve(self, *args, **kwargs):
            result = super().solve(*args, **kwargs)
            if not torch.isfinite(result['actions']).all() or not np.isfinite(result['costs']).all():
                raise ValueError('Nonfinite CEM result')
            solves.append({'elite_mean_costs': result['costs'], 'actions_shape': list(result['actions'].shape)})
            return result
    class CheckedPolicy(swm.policy.WorldModelPolicy):
        def get_action(self, info_dict, **kwargs):
            result = super().get_action(info_dict, **kwargs)
            if result.shape != (n, 2) or not np.isfinite(result).all():
                raise ValueError('Invalid executed action')
            actions.append(result.tolist())
            return result
    solver = CheckedCEM(model=model, batch_size=1, num_samples=cfg['num_samples'], n_steps=cfg['cem_steps'], topk=cfg['topk'],
                        var_scale=1., seed=42, device='cpu')
    policy = CheckedPolicy(solver=solver, config=swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5),
                           process=processors, transform={'pixels': transform, 'goal': transform})
    save('swm_source.json', {cls.__name__: {'path': inspect.getfile(cls),
         'sha256': hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()}
         for cls in [swm.World, swm.solver.CEMSolver, swm.policy.WorldModelPolicy, swm.data.HDF5Dataset]})
    world = None
    observation_audit = {}
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        try:
            world = swm.World('swm/PushT-v1', num_envs=n, image_shape=(224, 224),
                              max_episode_steps=100, history_size=1, frame_skip=1)
            # Observe native results without changing physics, bounds, or observations.
            for env_index, wrapped in enumerate(world.envs.unwrapped.envs):
                raw_env = wrapped.unwrapped
                native_step = raw_env.step
                def audited_step(action, native_step=native_step, raw_env=raw_env, env_index=env_index):
                    output = native_step(action)
                    for key, value in output[0].items():
                        value = np.asarray(value)
                        space = raw_env.observation_space[key]
                        if not np.isfinite(value).all():
                            raise ValueError('Nonfinite native observation: ' + key)
                        entry = observation_audit.setdefault(f'{env_index}:{key}', {
                            'low': space.low.tolist(), 'high': space.high.tolist(),
                            'dtype': str(value.dtype), 'space_dtype': str(space.dtype),
                            'min': value.tolist(), 'max': value.tolist(),
                            'out_of_bounds_counts': [0] * value.size, 'steps': 0})
                        entry['min'] = np.minimum(entry['min'], value).tolist()
                        entry['max'] = np.maximum(entry['max'], value).tolist()
                        entry['steps'] += 1
                        entry['out_of_bounds_counts'] = (np.asarray(entry['out_of_bounds_counts']) +
                            ((value < space.low) | (value > space.high))).tolist()
                    return output
                raw_env.step = audited_step
            world.set_policy(policy)
            metrics = world.evaluate_from_dataset(dataset, episodes_idx=ep[selected_small].tolist(),
                start_steps=steps[selected_small].tolist(), goal_offset_steps=25, eval_budget=50,
                callables=[{'method': '_set_state', 'args': {'state': {'value': 'state'}}},
                           {'method': '_set_goal_state', 'args': {'goal_state': {'value': 'goal_state'}}}],
                save_video=False)
            if len(actions) != 50 or len(solves) != 2:
                raise ValueError(f'Unexpected loop counts: actions={len(actions)}, replans={len(solves)}')
            result = {'passed': True, 'steps_per_env': len(actions), 'replans': len(solves),
                      'success_rate': float(metrics['success_rate']),
                      'episode_successes': np.asarray(metrics['episode_successes']).tolist(),
                      'scope': 'CPU evaluation under saved config; historical equivalence not established.'}
            return result
        finally:
            save('closed_loop_trace.json', {'solves': solves, 'actions': actions})
            save('observation_audit.json', observation_audit)
            save('warnings.json', sorted(set(str(w.message) for w in captured)))
            if world is not None:
                world.envs.close()
