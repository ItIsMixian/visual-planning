"""Run one fixed arm/seed in fresh batches; keep completed batches on restart."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def prepare_batch(batch, expected_ids, seed, arm, resume):
    """Return True for verified completion; preserve interrupted attempts separately."""
    result = batch / 'result.json'
    completed = False
    if result.exists():
        try:
            completed = json.loads(result.read_text()).get('completed', False)
        except json.JSONDecodeError:
            pass  # SIGKILL can interrupt the final JSON write.
    if completed:
        pair = json.loads((batch / 'pairing.json').read_text())
        cfg = json.loads((batch / 'eval_config.json').read_text())
        audit = json.loads((batch / 'action_audit.json').read_text())
        scenes = json.loads((batch / 'scenes.json').read_text())
        assert pair['cohort_scene_ids'] == expected_ids
        assert pair['selection_sha256'] == '1a948b6a391319cde5cb680559d3fdaf6a63efe56fcd29425356e13d9722fb89'
        assert cfg['seed'] == seed and cfg['receding_horizon'] == (5 if arm == 'A' else 1)
        assert cfg['cem_steps'] == (30 if arm == 'A' else 6)
        assert cfg['samples'] == 300 and cfg['action_bounds'] == 'projected'
        assert audit['outside_box_components'] == 0
        assert [s['cohort_scene'] for s in scenes] == expected_ids
        assert (batch / 'actions.json').exists() and (batch / 'success_trace.json').exists()
        for name, source in [('executed_eval.py', 'eval_cube_cpu.py'),
                             ('executed_model_adapter.py', 'cube_model_adapter.py')]:
            assert (batch / name).read_bytes() == Path(__file__).with_name(source).read_bytes()
        return True
    log = batch.with_suffix('.log')
    if batch.exists() or log.exists():
        if not resume or (batch / 'failure.json').exists():
            raise RuntimeError(f'Unreviewed execution failure retained: {batch}')
        archive = batch.parent / 'interrupted'
        archive.mkdir(exist_ok=True)
        attempt = len(list(archive.glob(batch.name + '-attempt-*'))) + 1
        if attempt > 3:
            raise RuntimeError(f'Interrupted attempt limit reached: {batch}')
        dest = archive / f'{batch.name}-attempt-{attempt:02d}'
        for path in [batch, log, dest]:
            if not path.resolve().is_relative_to(batch.parent.resolve()):
                raise ValueError('Recovery path escaped the arm/seed directory')
        dest.mkdir(exist_ok=False)
        if batch.exists():
            batch.rename(dest / 'partial')
        if log.exists():
            log.rename(dest / 'output.log')
        (dest / 'recovery.json').write_text(json.dumps({
            'reason': 'no completed result and no Python failure report',
            'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
            'restart_count': os.environ.get('SLURM_RESTART_COUNT'),
            'action': 'preserve partial evidence and replay same fixed batch'}, indent=2))
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--task-index', type=int, choices=range(6), required=True)
    p.add_argument('--resume-interrupted', action='store_true')
    args = p.parse_args()
    arm = 'A' if args.task_index % 2 == 0 else 'B'
    seed = 42 + args.task_index // 2
    frozen = json.loads(args.selection.read_text())
    assert hashlib.sha256(args.selection.read_bytes()).hexdigest() == '1a948b6a391319cde5cb680559d3fdaf6a63efe56fcd29425356e13d9722fb89'
    eligible = [s for s in frozen['scenes'] if s['initial_goal_distance_m'] > .04]
    assert len(eligible) == 193 and len({s['episode'] for s in eligible}) == 193
    output = args.output / f'{arm}-seed{seed}'
    output.mkdir(parents=True, exist_ok=True)
    # Linux flock is released by the kernel on termination, including SIGKILL.
    # Keep this descriptor alive throughout the entire arm/seed run.
    import fcntl
    lock = (output / 'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if int(os.environ.get('SLURM_RESTART_COUNT', '0')) > 3:
        raise RuntimeError('Scheduler restart limit exceeded; retain progress for review')
    for start in range(0, len(eligible), 10):
        n = min(10, len(eligible) - start)
        batch = output / f'batch-{start:03d}'
        if prepare_batch(batch, [s['scene'] for s in eligible[start:start+n]],
                         seed, arm, args.resume_interrupted):
            print(f'SKIP VERIFIED {arm} seed={seed} scenes={start}:{start+n}', flush=True)
            continue
        command = [sys.executable, str(Path(__file__).with_name('eval_cube_cpu.py')),
                   '--root', str(args.root), '--output', str(batch), '--num-eval', str(n),
                   '--selection-file', str(args.selection), '--scene-start', str(start),
                   '--cem-seed', str(seed), '--cem-steps', '30' if arm == 'A' else '6',
                   '--replan-blocks', '5' if arm == 'A' else '1', '--no-video']
        print(f'START {arm} seed={seed} scenes={start}:{start+n}', flush=True)
        with (output / f'batch-{start:03d}.log').open('x') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        print(f'COMPLETE {arm} seed={seed} scenes={start}:{start+n}', flush=True)
    (output / 'completed.json').write_text(json.dumps(dict(arm=arm, seed=seed, scenes=len(eligible))))


if __name__ == '__main__':
    main()
