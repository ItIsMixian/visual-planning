"""Post-hoc score-error decomposition on the frozen CEM bank, without training.

Oracle sign corrections use realized costs and cannot be deployed. Fixed-pair
time traces condition on endpoint failure; they are not early-stop policies.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from visual_planning.candidate_diagnostics import compare_candidate_costs

HORIZONS = (5, 10, 15, 20, 25)


def selection(cost, distances):
    cost, distances = np.asarray(cost), np.asarray(distances)
    indices = np.flatnonzero(cost == cost.min())
    return dict(indices=indices.tolist(), success=float((distances[indices] <= .04).mean()),
                distance_m=float(distances[indices].mean()))


def oracle_scores(predicted, realized):
    """Correct one sign for ALL candidates, without using success labels."""
    p, a = np.asarray(predicted), np.asarray(realized)
    return dict(predicted=p, realized=a, correct_optimism=np.maximum(p, a),
                correct_pessimism=np.minimum(p, a))


def pair_trace(bad, good):
    trace = []
    for h in HORIZONS:
        b, g = bad[h], good[h]
        eb = b['predicted_goal_cost'] - b['actual_goal_cost']
        eg = g['predicted_goal_cost'] - g['actual_goal_cost']
        actual_gap = b['actual_goal_cost'] - g['actual_goal_cost']
        predicted_gap = b['predicted_goal_cost'] - g['predicted_goal_cost']
        np.testing.assert_allclose(predicted_gap, actual_gap + eb - eg, atol=1e-7)
        trace.append(dict(step=h, actual_bad_minus_good=actual_gap,
                          predicted_bad_minus_good=predicted_gap,
                          bad_score_error=eb, good_score_error=eg,
                          # Positive terms push ranking toward the failed action.
                          bad_optimism=max(-eb, 0), good_pessimism=max(eg, 0),
                          bad_pessimism=max(eb, 0), good_optimism=max(-eg, 0),
                          strict_reversal=bool(actual_gap > 0 and predicted_gap < 0),
                          bad_distance_m=b['actual_distance_m'],
                          good_distance_m=g['actual_distance_m']))
    end = trace[-1]
    pattern = ('both_optimistic' if end['bad_score_error'] < 0 and end['good_score_error'] < 0
               else 'both_pessimistic' if end['bad_score_error'] > 0 and end['good_score_error'] > 0
               else 'bad_optimistic_good_pessimistic' if end['bad_score_error'] < 0 and end['good_score_error'] > 0
               else 'other_or_zero')
    flips = [t['step'] for t in trace if t['strict_reversal']]
    return dict(bad=bad[25]['candidate'], good=good[25]['candidate'], pattern=pattern,
                first_observed_reversal=flips[0] if flips else None, trace=trace)


def scene_analysis(rows):
    lookup = {}
    for r in rows:
        key = (r['candidate'], r['step'])
        if key in lookup:
            raise ValueError('Duplicate candidate/time measurement')
        lookup[key] = r
        for k in ('predicted_goal_cost', 'actual_goal_cost', 'actual_distance_m', 'prediction_error'):
            if not np.isfinite(r[k]) or r[k] < 0:
                raise ValueError('Invalid nonnegative measurement')
        if r['endpoint_success'] != (r['actual_distance_m'] <= .04):
            raise ValueError('Success label does not match protocol')
    names = sorted({r['candidate'] for r in rows})
    if set(lookup) != {(n, h) for n in names for h in HORIZONS}:
        raise ValueError('Incomplete time grid')
    hs = {}
    for h in HORIZONS:
        rr = [lookup[n, h] for n in names]
        p, a, d = (np.array([r[k] for r in rr]) for k in
                   ('predicted_goal_cost', 'actual_goal_cost', 'actual_distance_m'))
        selections = {k: selection(v, d) for k, v in oracle_scores(p, a).items()}
        rank = compare_candidate_costs(p, a, d)
        hs[str(h)] = dict(coverage=bool((d <= .04).any()), selections=selections,
                          spearman=rank['predicted_vs_realized_spearman'])
    final = hs['25']; s = final['selections']
    # Preserve mixed ties as a separate group, never break them by outcome.
    if any(s[k]['success'] not in (0, 1) for k in ('predicted', 'realized')):
        group = 'mixed_tie'
    elif not final['coverage']:
        group = 'no_success_candidate'
    elif s['predicted']['success']:
        group = 'predicted_success'
    elif s['realized']['success']:
        group = 'prediction_failure_realized_success'
    else:
        group = 'both_fail_covered'
    pairs = []
    if final['coverage'] and s['predicted']['success'] < 1:
        good = [n for n in names if lookup[n,25]['endpoint_success']]
        best = min(lookup[n,25]['actual_goal_cost'] for n in good)
        good = [n for n in good if lookup[n,25]['actual_goal_cost'] == best]
        for i in s['predicted']['indices']:
            b = names[i]
            if lookup[b,25]['endpoint_success']:
                continue
            for g in good:
                pairs.append(pair_trace({h:lookup[b,h] for h in HORIZONS},
                                        {h:lookup[g,h] for h in HORIZONS}))
    return dict(scene=rows[0]['scene'], group=group, names=names, horizons=hs, pairs=pairs)


def paired_ci(values):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261010)
    boot = x[rng.integers(len(x), size=(10000, len(x)))].mean(1)
    return dict(n=len(x), mean=float(x.mean()), ci95=np.quantile(boot,[.025,.975]).tolist())


def main():
    ap = argparse.ArgumentParser(__doc__)
    for k in ('run', 'reference', 'output'):
        ap.add_argument('--'+k, type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        ref = json.loads(args.reference.read_text(encoding='utf-8'))
        scenes, inputs = [], []
        ids = [x['scene'] for x in ref['groups']['without_expert']['25']['scenes']]
        for i in ids:
            valid = [p for p in (args.run/f'scene-{i:03d}').glob('replay-*')
                     if (p/'result.json').exists() and json.loads((p/'result.json').read_text())['completed']]
            if len(valid) != 1:
                raise ValueError(f'Expected one completed replay for {i}')
            path = valid[0]/'measurements.json'; raw = path.read_bytes()
            rows = [r for r in json.loads(raw) if r['candidate'] != 'expert']
            if len(rows) != 62*5 or any(r['scene'] != i for r in rows):
                raise ValueError('Unexpected candidate count or scene')
            scenes.append(scene_analysis(rows))
            inputs.append(dict(path=path.relative_to(args.run).as_posix(), sha256=hashlib.sha256(raw).hexdigest()))
        # Verify selections against independently archived summary at every horizon.
        for h in map(str, HORIZONS):
            expected = {r['scene']: r for r in ref['groups']['without_expert'][h]['scenes']}
            for r in scenes:
                got, want = r['horizons'][h], expected[r['scene']]
                assert got['coverage'] == want['coverage']
                for method in ('predicted', 'realized'):
                    np.testing.assert_allclose(got['selections'][method]['success'], want[method]['success'])
        totals = {}
        for h in map(str, HORIZONS):
            selected = [s['horizons'][h]['selections'] for s in scenes]
            totals[h] = dict(coverage=sum(s['horizons'][h]['coverage'] for s in scenes),
                success_counts={m:sum(s[m]['success'] for s in selected) for m in selected[0]},
                paired_gain={m:paired_ci([s[m]['success']-s['predicted']['success'] for s in selected])
                             for m in selected[0] if m != 'predicted'},
                spearman_mean=float(np.mean([s['horizons'][h]['spearman'] for s in scenes
                                             if s['horizons'][h]['spearman'] is not None])))
        focus = [s for s in scenes if s['group']=='prediction_failure_realized_success']
        # Counts below use scene weights when exact ties create several comparator pairs.
        patterns, onset = Counter(), Counter()
        for s in focus:
            for p in s['pairs']:
                patterns[p['pattern']] += 1/len(s['pairs'])
                onset[str(p['first_observed_reversal'])] += 1/len(s['pairs'])
        result = dict(complete=True, reference_all_horizons_reproduced=True,
            scope='Exploratory data-internal diagnostic; oracle costs unavailable at deployment; no causal claim about network internals.',
            config=dict(horizons=HORIZONS, threshold_m=.04, exclude_expert=True, bootstrap_seed=20261010, bootstrap_replicates=10000),
            groups=dict(Counter(s['group'] for s in scenes)), totals=totals,
            rescued_pair_patterns=dict(patterns), rescued_pair_first_reversal=dict(onset),
            scenes=scenes, input_hashes=inputs, reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            python=platform.python_version(), numpy=np.__version__,
            git_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            git_status=subprocess.check_output(['git','status','--short'],text=True))
        (args.output/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps({k:result[k] for k in ('groups','totals','rescued_pair_patterns','rescued_pair_first_reversal')},indent=2))
    except Exception:
        import traceback
        (args.output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
