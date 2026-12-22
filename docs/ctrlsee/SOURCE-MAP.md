# Evidence map

The research checkout is [visual-planning](https://github.com/ItIsMixian/visual-planning). The analysis paths below are relative to its original `runs` directory. The eight historical scripts are provenance records. The package reads their saved data directly and never imports or executes them.

| Historical file | Current module in `visual_planning.ctrlsee` | Scope |
| --- | --- | --- |
| `cross-task-action-geometry-001/shortlist.py` | candidates.py | Score minima, coverage and replay inside each shortlist |
| `cross-task-action-geometry-001/traces.py` | candidates.py | Stepwise Spearman correlations, with and without the final mean and zero plan |
| `pusht-action-visual-displacement-001/run.py` | scoring.py, interventions.py | Integrate raw actions, combine displacement and terminal costs, check split IDs |
| `pusht-action-vision-edges-001/run.py` | controls.py, interventions.py | Recompute three edge-based choices from the recorded locations and check the stored centroid choices |
| `cross-task-component-score-001/run.py` | scoring.py, sources.py | Apply the frozen component weights and check the original fit and calibration split |
| `cross-task-component-score-001/test.py` | archives.py, interventions.py | Rebuild the matched distances and held-out choices directly from features |
| `pusht-clean-mean-swap-001/tables.py` | controls.py, comparison.py | Exchange the mean in raw banks and validate every cell before resampling |
| `pusht-duel-score-factorial-002/mechanism.py` | sources.py, comparison.py | Read terminal costs for each rule and check every two-plan decision, including the corrected velocity control |

## Required records for the optional rebuild

- `RUNS` points to the private experiment directory. Required subdirectories include four-cell-diagnostics-001, heldout-three-task-001, cross-task-action-geometry-001, cross-task-component-score-001, cross-task-remedy-calibration-001, pusht-action-visual-displacement-001, pusht-action-vision-cnn-001, pusht-action-vision-edges-001, pusht-clean-mean-swap-001, pusht-duel-score-factorial-001 and -002 and pusht-own-plan-duel-001. Keep the original folder names. The CNN inputs are checked against the edge run's input digest.
- `CUBE_ZIP` is cube-v2-development-scores-001.zip. `CJEPA_ZIP` is component-cjepa-clean105-001.zip. `OFFLINE_JSON` is the pose export from the separate LeWM checkout, runs/pusht-homepage-study-002/offline.json.
- Baseline inputs are identified in data/input-sha256.json and terms/term-inputs.json. The optional rebuild records its own expanded input inventory in run.json and data/input-sha256.json. It checks the 105 held-out rows against the validation protocol. The earlier 121-scene calibration set remains separate.
- The velocity intervention uses terminal costs already produced by the corrected ablation. The image controls use saved predictions and the original physical labels. Model training, simulator replay, proposal generation and fitting the controls remain separate research stages. Their checkpoints and simulator data are outside this distribution.

## Earlier sources

The original local revision b6df6673814c077727d60bfc142719039e0f8bfd corresponds to public revision d5840fe. Public commits retain the incremental development sequence with site identifiers and private document links removed from the new changes. This identifies the checkout, not a commit containing every historical script. The original repository documents the baseline model adapters and dataset setup in its README and docs/teammate_guide.md. The eight historical source hashes below identify the files present at migration.

```text
ab2d9ed6a8acd67a7dc789d502e326098b05dcb8e8a2655bd2bead373f7aab4b  cross-task-action-geometry-001/shortlist.py
63c5088c0803d5383dd0d8c2a137c52490b4e2b3111823122b6a397e8852b985  cross-task-action-geometry-001/traces.py
d6d54af4b409409d6e6e8d843c4431a2d02c91de72553975f93fc3ae925b3a00  pusht-action-visual-displacement-001/run.py
7a040c2990aa40923028172fbddc289e546d9004cf3cc832e8209e6f004ddc2d  pusht-action-vision-edges-001/run.py
2713cb2efcb735f79b3a9b73a5629835c7808d832a9ee29a4792f5c49826640c  cross-task-component-score-001/run.py
bd598b529392715905617e7e82107bc888fbee3852078229e2cd280512286333  cross-task-component-score-001/test.py
4672aaaea3f22a6beb8680b6767de6de41b4416c2b74fdd10df14b36025940c1  pusht-clean-mean-swap-001/tables.py
329f67a69c1307d93becd3c74021546b279bcf1f2a0e1830fc520fd6ffb0183e  pusht-duel-score-factorial-002/mechanism.py
```

## Team search evidence

The 10 December presentation supplied the paired gains, losses and reported intervals for the planner comparison in Section 3. Slides 1–3 contain the comparison and slide 4 the order follow-up. The deck SHA-256 is `ba3e6e1a9b2f7caee01bf7be9647ba0aeae385ab1e64b387f711b5a11def672c`. The final presentation SHA-256 is `6c3f7a92656bae0595a26a7f7fa8165288a5d8d6fcc0977e654f32f62a51bc20`. Search code, individual paired outcomes, swap logs and the exact interval procedure are still required for an independent replication.
