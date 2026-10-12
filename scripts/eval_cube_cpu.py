"""Reproducible Cube evaluation of the official HF checkpoint.

Uses unmodified official model files through a logged import adapter and the
installed SWM evaluator. Explicit smoke and full-budget pilot profiles.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import traceback


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Goal row relative to start for goal_offset_steps=25. SWM 0.0.6 slices
# [start, end) and takes the last row (start+24); SWM >=0.1.0 loads
# start+goal_offset+1 rows, i.e. start+25.
GOAL_ENDPOINTS = {'inclusive': 25, 'native': 24}


def goal_step_offset(endpoint):
    if endpoint not in GOAL_ENDPOINTS:
        raise ValueError(f'Unknown goal endpoint: {endpoint}')
    return GOAL_ENDPOINTS[endpoint]



class ProjectedActionCost:
    """Project native SWM 0.0.6 CEM candidates IN PLACE before scoring.

    Native solve() gathers elites from this same tensor after get_cost returns.
    In-place projection therefore constrains both model inputs and CEM updates,
    without duplicating or editing the official solver. Pin and test this contract.
    Bounds are expressed in raw environment units, then standardized per channel.
    """
    def __init__(self, model, mean, scale, low, high, action_block=5):
        import numpy as np
        self.model = model
        mean, scale, low, high = map(np.asarray, (mean, scale, low, high))
        if not (mean.shape == scale.shape == low.shape == high.shape):
            raise ValueError('Boundary/scaler shape mismatch')
        if not np.all(np.isfinite([mean, scale, low, high])) or np.any(scale <= 0) or np.any(low >= high):
            raise ValueError('Invalid finite bounds or scaler')
        self.low = np.tile((low - mean) / scale, action_block)
        self.high = np.tile((high - mean) / scale, action_block)
        self.projected_components = self.total_components = self.calls = 0

    def get_cost(self, info, actions):
        import torch
        low = torch.as_tensor(self.low, dtype=actions.dtype, device=actions.device)
        high = torch.as_tensor(self.high, dtype=actions.dtype, device=actions.device)
        if actions.shape[-1] != len(low) or not torch.isfinite(actions).all():
            raise ValueError('Invalid candidate shape or values')
        self.projected_components += int(((actions < low) | (actions > high)).sum())
        self.total_components += actions.numel()
        self.calls += 1
        actions.clamp_(min=low, max=high)
        return self.model.get_cost(info, actions)


def check_boundary_contract(swm):
    """Exercise real CEM elite update, nonidentity scaling, and no-op bounds."""
    import numpy as np
    import torch
    from gymnasium.spaces import Box
    class Spy:
        seen = None
        def get_cost(self, info, actions):
            self.seen = actions.clone()
            # Unconstrained optimum lies outside the raw action box.
            return ((actions - 100) ** 2).sum((-1, -2))
    spy = Spy()
    mean, scale = np.array([.3, -.6]), np.array([.2, 2.])
    wrapped = ProjectedActionCost(spy, mean, scale, -np.ones(2), np.ones(2), 2)
    candidates = torch.tensor([[[[-100., 100., 0., 0.]]]])
    identity = candidates.data_ptr()
    wrapped.get_cost({}, candidates)
    assert identity == candidates.data_ptr()
    raw = candidates.numpy().reshape(-1, 2) * scale + mean
    assert np.all(raw >= -1-1e-6) and np.all(raw <= 1+1e-6)
    torch.testing.assert_close(candidates, spy.seen)
    feasible = torch.zeros(1, 2, 1, 4)
    copy = feasible.clone()
    wrapped.get_cost({}, feasible)
    torch.testing.assert_close(feasible, copy)
    solver = swm.solver.CEMSolver(model=wrapped, batch_size=1, num_samples=32, n_steps=3, topk=8, seed=42, device='cpu')
    solver.configure(action_space=Box(-1., 1., (1, 2)), n_envs=1,
                     config=swm.PlanConfig(horizon=2, receding_horizon=2, action_block=2))
    result = solver.solve({'pixels': torch.zeros(1, 1)})
    costs = ((spy.seen - 100) ** 2).sum((-1, -2))
    indices = costs.topk(8, largest=False).indices[0]
    torch.testing.assert_close(result['actions'][0], spy.seen[0, indices].mean(0))
    raw_plan = result['actions'].numpy().reshape(-1, 2) * scale + mean
    assert np.all(raw_plan >= -1-1e-6) and np.all(raw_plan <= 1+1e-6)
    try:
        wrapped.get_cost({}, torch.full((1, 1, 1, 4), float('nan')))
    except ValueError:
        pass
    else:
        raise AssertionError('Nonfinite candidate accepted')
    return {'passed': True, 'checks': ['raw/standardized units', 'block channel order', 'in-place candidate identity',
                                     'feasible candidate unchanged', 'actual CEM elite mean matches projected candidates', 'finite validation']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--num-eval', type=int, default=30)
    parser.add_argument('--profile', choices=['smoke', 'pilot'], default='pilot')
    parser.add_argument('--action-bounds', choices=['native', 'projected'], default='projected')
    parser.add_argument('--reference-run', type=Path)
    parser.add_argument('--selection-file', type=Path)
    parser.add_argument('--scene-start', type=int, default=0)
    parser.add_argument('--cem-seed', type=int, default=42)
    parser.add_argument('--cem-steps', type=int)
    parser.add_argument('--replan-blocks', type=int, choices=[1, 5], default=5)
    parser.add_argument('--goal-endpoint', choices=sorted(GOAL_ENDPOINTS), default='inclusive',
                        help='inclusive: goal start+25 (SWM >=0.1.0); native: unmodified SWM 0.0.6 start+24')
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    if args.selection_file and args.reference_run:
        parser.error('selection-file and reference-run are mutually exclusive')
    if args.scene_start < 0 or (args.cem_steps is not None and args.cem_steps < 1):
        parser.error('Invalid scene start or CEM iterations')
    if not 1 <= args.num_eval <= 50:
        parser.error('num-eval must be between 1 and 50')
    root, out = args.root.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2), encoding='utf-8')
    import shutil
    shutil.copyfile(__file__, out / 'executed_eval.py')
    shutil.copyfile(Path(__file__).with_name('cube_model_adapter.py'), out / 'executed_model_adapter.py')
    os.environ.update(CUDA_VISIBLE_DEVICES='', MUJOCO_GL='egl',
                      LIBGL_ALWAYS_SOFTWARE='1', EGL_PLATFORM='surfaceless')
    world = None
    try:
        import hdf5plugin  # noqa: F401
        import numpy as np
        import torch
        from sklearn.preprocessing import StandardScaler
        from torchvision.transforms import v2
        import stable_worldmodel as swm
        torch.set_num_threads(4)
        if args.action_bounds == 'projected':
            save('boundary_tests.json', check_boundary_contract(swm))
        torch.manual_seed(42)
        save('environment.json', {d.metadata['Name']: d.version for d in importlib.metadata.distributions()})
        from cube_model_adapter import load_cube_model
        model, cfg = load_cube_model(root, save)
        class CostAdapter:
            calls = 0
            def get_cost(self, info, actions):
                pred = model.rollout(info, actions, history_size=cfg['predictor']['num_frames'])['predicted_emb']
                goal = info['goal'][:, 0]
                target = model.encode({'pixels': goal})['emb'][:, -1]
                costs = ((pred[:, :, -1] - target[:, None]) ** 2).sum(-1)
                if not torch.isfinite(costs).all():
                    raise ValueError('Nonfinite planning costs')
                self.calls += 1
                if self.calls % 30 == 0:
                    print(f'COST BATCH {self.calls} {time.strftime("%H:%M:%S")}', flush=True)
                return costs
        cost_model = CostAdapter()
        class InclusiveGoalDataset(swm.data.HDF5Dataset):
            def load_chunk(self, episodes_idx, start, end):
                # SWM 0.0.6 slices [start, end); its evaluator uses the last
                # frame as goal. Include end explicitly to mean exactly +25.
                chunks = super().load_chunk(episodes_idx, start, np.asarray(end) + 1)
                for chunk, s, e in zip(chunks, start, end):
                    assert int(chunk['step_idx'][0]) == int(s)
                    assert int(chunk['step_idx'][-1]) == int(e)
                return chunks
        if importlib.metadata.version('stable-worldmodel') != '0.0.6':
            raise ValueError('Re-audit dataset endpoint adapter for this SWM version')
        goal_offset = goal_step_offset(args.goal_endpoint)
        dataset_cls = InclusiveGoalDataset if args.goal_endpoint == 'inclusive' else swm.data.HDF5Dataset
        dataset = dataset_cls('ogbench/cube_single_expert', cache_dir=root / 'data/lewm', keys_to_cache=['action'])
        actions = dataset.get_col_data('action')
        scaler = StandardScaler().fit(actions[~np.isnan(actions).any(axis=1)])
        save('scaler.json', {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(), 'fit_count': int(scaler.n_samples_seen_),
                             'scope': 'all non-NaN actions matching official eval', 'action_sha256': hashlib.sha256(actions.tobytes()).hexdigest()})
        transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                                v2.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225]), v2.Resize(224)])
        ep = dataset.get_col_data('ep_idx').reshape(-1)
        steps = dataset.get_col_data('step_idx').reshape(-1)
        episodes, inv = np.unique(ep, return_inverse=True)
        max_steps = np.full(len(episodes), -1, dtype=np.int64)
        np.maximum.at(max_steps, inv, steps.astype(np.int64))
        valid = np.flatnonzero(steps <= max_steps[inv] - 25)
        selected = valid[np.random.default_rng(42).choice(len(valid) - 1, size=50, replace=False)]
        small = np.sort(selected[:args.num_eval])
        reference = args.reference_run.resolve() if args.reference_run else None
        scene_ids = list(range(args.num_eval))
        if args.selection_file:
            frozen = json.loads(args.selection_file.read_text(encoding='utf-8'))
            eligible = [s for s in frozen['scenes'] if s['initial_goal_distance_m'] > .04]
            chunk = eligible[args.scene_start:args.scene_start + args.num_eval]
            assert len(chunk) == args.num_eval
            small = np.asarray([s['row'] for s in chunk], dtype=np.int64)
            scene_ids = [s['scene'] for s in chunk]
            assert len(set(small.tolist())) == args.num_eval and np.isin(small, valid).all()
            assert ep[small].tolist() == [s['episode'] for s in chunk]
            assert steps[small].tolist() == [s['start_step'] for s in chunk]
            save('pairing.json', {'selection_sha256': digest(args.selection_file),
                                 'cohort_scene_ids': scene_ids, 'nontrivial_start': args.scene_start})
        if reference is not None:
            fixed = json.loads((reference / 'selection.json').read_text())
            small = np.asarray(fixed['eval_rows'], dtype=np.int64)
            assert len(small) == args.num_eval and len(set(small.tolist())) == args.num_eval
            assert np.isin(small, valid).all()
            assert ep[small].tolist() == fixed['episodes'] and steps[small].tolist() == fixed['steps']
            save('pairing.json', {'reference_run': reference.name, 'selection_sha256': digest(reference / 'selection.json'),
                                 'same_rows_episodes_start_steps': True})
        save('selection.json', {'rule': 'frozen cohort, initially unsuccessful only' if args.selection_file else 'seed-42 official draw of 50, take random draw prefix THEN sort; fixed before outcomes', 'all_rows': selected.tolist() if not args.selection_file else None,
                                'eval_rows': small.tolist(), 'episodes': ep[small].tolist(), 'steps': steps[small].tolist()})
        # Independent/same-candidate/permutation checks before simulator execution.
        row = int(small[0])
        import h5py
        with h5py.File(root / 'data/lewm/ogbench/cube_single_expert.h5', 'r') as f:
            images = [transform(torch.from_numpy(f['pixels'][i]).permute(2, 0, 1)) for i in [row, row + goal_offset]]
        norm = scaler.transform(actions[row:row + 25])
        np.testing.assert_allclose(scaler.inverse_transform(norm), actions[row:row + 25], atol=1e-6)
        bank = torch.from_numpy(np.stack([norm.reshape(5, 25), norm[::-1].copy().reshape(5, 25), np.zeros((5, 25)), norm.reshape(5, 25)])).float()[None]
        def info(n):
            return {k: im[None, None, None].expand(1, n, 1, 3, 224, 224).clone() for k, im in zip(['pixels', 'goal'], images)}
        with torch.inference_mode():
            costs = cost_model.get_cost(info(4), bank)
            singles = torch.cat([cost_model.get_cost(info(1), bank[:, j:j+1]) for j in range(4)], 1)
            torch.testing.assert_close(costs, singles, atol=1e-4, rtol=1e-5)
            torch.testing.assert_close(costs[:, 0], costs[:, 3])
            order = [2, 0, 3, 1]
            torch.testing.assert_close(cost_model.get_cost(info(4), bank[:, order]), costs[:, order], atol=1e-4, rtol=1e-5)
        save('contract.json', {'passed': True, 'costs': costs.tolist(), 'batch_single_max_abs': float((costs - singles).abs().max())})
        print('REAL-DATA CONTRACT PASS', flush=True)
        config = dict(seed=42, num_eval=args.num_eval, samples=300 if args.profile == 'pilot' else 32, cem_steps=30 if args.profile == 'pilot' else 3, topk=30 if args.profile == 'pilot' else 8, horizon=5, receding_horizon=5,
                      action_block=5, goal_offset=25, eval_budget=50, device='cpu', observation_history=1,
                      predictor_context=cfg['predictor']['num_frames'], terminate_at_goal=True,
                      endpoint_adapter=('include end row: goal exactly start+25; native 0.0.6 would use start+24'
                                        if args.goal_endpoint == 'inclusive' else 'native SWM 0.0.6 slicing: goal start+24'),
                      reset_seed=list(range(42, 42 + args.num_eval)),
                      action_bounds=args.action_bounds,
                      profile=args.profile)
        config.update(seed=args.cem_seed, cem_steps=args.cem_steps or config['cem_steps'],
                      receding_horizon=args.replan_blocks,
                      reset_seed=[42 + i for i in scene_ids])
        if reference is not None:
            previous = json.loads((reference / 'eval_config.json').read_text())
            for key in config:
                if key != 'action_bounds':
                    assert config[key] == previous[key], f'Paired protocol mismatch: {key}'
            assert json.loads((reference / 'scaler.json').read_text()) == json.loads((out / 'scaler.json').read_text())
        save('eval_config.json', config)
        trace = []
        numerical_corrections = []
        class CheckedPolicy(swm.policy.WorldModelPolicy):
            def get_action(self, *a, **kw):
                action = super().get_action(*a, **kw)
                if action.shape != (args.num_eval, 5) or not np.isfinite(action).all():
                    raise ValueError('Invalid executed action')
                if args.action_bounds == 'projected':
                    low, high = self.env.action_space.low, self.env.action_space.high
                    if np.any(action < low - 1e-6) or np.any(action > high + 1e-6):
                        raise ValueError('Planned mean outside raw action bounds')
                    corrected = np.clip(action, low, high)
                    numerical_corrections.append(int(np.count_nonzero(corrected != action)))
                    action = corrected
                trace.append(action.tolist())
                return action
        solver = swm.solver.CEMSolver(model=cost_model, batch_size=1, num_samples=config['samples'], n_steps=config['cem_steps'], topk=config['topk'], var_scale=1., seed=args.cem_seed, device='cpu')
        policy = CheckedPolicy(solver=solver, config=swm.PlanConfig(horizon=5, receding_horizon=args.replan_blocks, action_block=5),
                               process={'action': scaler}, transform={'pixels': transform, 'goal': transform})
        class SeededWorld(swm.World):
            def reset(self, seed=None, options=None):
                return super().reset(seed=config['reset_seed'] if seed is None else seed, options=options)
            def step(self, *a, **kw):
                value = super().step(*a, **kw)
                successes.append(np.asarray(self.terminateds, dtype=bool).tolist())
                if len(successes) % 5 == 0:
                    print(f'ENV STEP {len(successes)}/50 successes={np.any(successes, axis=0).sum()}', flush=True)
                return value
        successes = []
        world = SeededWorld('swm/OGBCube-v0', num_envs=args.num_eval, image_shape=(224, 224), max_episode_steps=100,
                          history_size=1, frame_skip=1, env_type='single', ob_type='states', multiview=False,
                          width=224, height=224, visualize_info=False, terminate_at_goal=True)
        bounded_cost = None
        if args.action_bounds == 'projected':
            # This adapter relies on native CEM gathering elites after get_cost.
            import inspect
            solver_file = Path(inspect.getfile(swm.solver.CEMSolver))
            if reference is not None:
                assert digest(solver_file) == digest(reference / 'protocol_sources/3_cem.py')
            low, high = world.envs.action_space.low[0], world.envs.action_space.high[0]
            bounded_cost = ProjectedActionCost(cost_model, scaler.mean_, scaler.scale_, low, high, 5)
            solver.model = bounded_cost
            save('bounds.json', {'raw_low': low.tolist(), 'raw_high': high.tolist(),
                                 'normalized_block_low': bounded_cost.low.tolist(), 'normalized_block_high': bounded_cost.high.tolist(),
                                 'solver_sha256': digest(solver_file), 'projection': 'in-place before cost and elite selection',
                                 'execution_guard': 'fail beyond 1e-6; clip only floating-point residue'})
        world.set_policy(policy)
        start = time.monotonic()
        try:
            metrics = world.evaluate_from_dataset(dataset, episodes_idx=ep[small].tolist(), start_steps=steps[small].tolist(),
                goal_offset_steps=25, eval_budget=50, save_video=not args.no_video, video_path=out / 'videos', callables=[
                    {'method': 'set_state', 'args': {'qpos': {'value': 'qpos'}, 'qvel': {'value': 'qvel'}}},
                    {'method': 'set_target_pos', 'args': {'cube_id': {'value': 0, 'in_dataset': False},
                                                         'target_pos': {'value': 'goal_privileged_block_0_pos'},
                                                         'target_quat': {'value': 'goal_privileged_block_0_quat'}}}])
        finally:
            save('actions.json', trace)
            save('success_trace.json', successes)
            if bounded_cost is not None:
                save('projection_audit.json', {'calls': bounded_cost.calls,
                    'projected_candidate_components': bounded_cost.projected_components,
                    'total_candidate_components': bounded_cost.total_components,
                    'execution_roundoff_corrections': sum(numerical_corrections)})
        arr = np.asarray(trace)
        save('action_audit.json', {'min': float(arr.min()), 'max': float(arr.max()),
                                 'outside_box_components': int((np.abs(arr) > 1).sum()), 'total_components': int(arr.size)})
        save('scenes.json', [{'scene': i, 'cohort_scene': scene_ids[i], 'row': int(row), 'episode': int(ep[row]), 'start_step': int(steps[row]),
                             'goal_step': int(steps[row]) + goal_offset, 'reset_seed': config['reset_seed'][i],
                             'success': bool(metrics['episode_successes'][i]),
                             'first_success_step': next((j + 1 for j, v in enumerate(successes) if v[i]), None),
                             'video': None if args.no_video else f'videos/rollout_{i}.mp4'} for i, row in enumerate(small)])
        save('result.json', {'completed': True, 'success_rate': float(metrics['success_rate']),
                             'episode_successes': np.asarray(metrics['episode_successes']).tolist(),
                             'action_steps': len(trace), 'elapsed_seconds': time.monotonic() - start,
                             'scope': 'frozen nontrivial cohort paired evaluation' if args.selection_file else ('full-planner-budget pilot with documented endpoint/reset adapters' if args.profile == 'pilot' else 'Reduced-budget integration smoke')})
        print((out / 'result.json').read_text(), flush=True)
    except BaseException:
        save('failure.json', {'traceback': traceback.format_exc()})
        raise
    finally:
        if world is not None:
            world.envs.close()


if __name__ == '__main__':
    main()
