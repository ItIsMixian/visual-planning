# Historical PushT protocol audit — 2026-10-08

The legacy baseline CEM16 logs report seed 42: 88%, seed 43: 78%, seed 99: 78%. Their mean is 81.3333%, matching the manuscript's 81.3% baseline. Files are under the legacy repository's `experiments/pusht/eval_logs/lewm_baseline_seed3072/`, named `pusht_eval_lewm_baseline_n0.0_cem16.txt`, with `_s43` and `_s99` suffixes for the other seeds.

The manuscript's frozen `paper/figures/data/main_intervention_results.json` records PI-LTC PushT evaluation seeds 42/43/44 with 96/94/82%, mean 90.6667%. These seed sets overlap but are not identical. Both use one training seed, 3072. The manuscript explicitly describes the historical controls as descriptive rather than fully paired.

## Matched settings

The seed-42 legacy baseline log and the new HPC run agree on 50 contexts, CEM 256 candidates / 16 iterations / 64 elites, variance scale 1, horizon 5, receding horizon 5, action block 5, goal offset 25, execution budget 50, 224-pixel inputs, and the `pusht_expert_train` dataset name. The old log records zero action noise and native `_set_state` / `_set_goal_state` calls; the new run also uses these calls without added action noise.

The available legacy `eval.py` and the new probe use equivalent valid-row filtering and `default_rng(42).choice(len(valid_indices)-1, size=50, replace=False)`, followed by sorting. Identical data rows and ordering would therefore give identical selections. However, the historical result log does not preserve row IDs or data hashes, and the current legacy source is not proof of the exact code used for that old run.

## What the new 90% means

The appropriate seed-matched historical reference is 88% (44/50), not the three-seed average of 81.3%. The new run is 90% (45/50), a net difference of one success. This is not proof that only one paired episode changed: historical row identity is not verified.

The old run used CUDA; the new run uses CPU and a logged instance-only compatibility adapter. Historical checkpoint bytes, dependency versions, and simulator/evaluator source hashes are not established by the old result log. Both paths delegate success accounting to stable-worldmodel; exact historical implementation equivalence is unverified. The new evaluator accumulates any success within the budget.

Thus the nominal planning protocol matches. A change in checkpoint, sampling, or success semantics has not been demonstrated, and none should be asserted as the cause of the two-point difference. Nor should CPU numerical variation be asserted as its proven cause. A controlled replay with fixed artifact hashes and row IDs is needed to attribute that difference.
