# Native CPU closed-loop integration check

Run `runs/closed-loop-001`, code `345fa33`, HPC job 5683 on b-10-180. No GPU used.

## What ran

The installed stable-worldmodel 0.0.6 WorldModelPolicy, CEMSolver and World.evaluate_from_dataset executed with the frozen LeWM checkpoint and explicit ViT compatibility adapter. Package source hashes are retained in swm_source.json. Thin subclasses only record and validate solver outputs/actions; they do not change planning.

- Two environments, 50 steps each, two replans, horizon/receding horizon/action block = 5/5/5.
- Reduced CEM: 32 samples, 3 iterations, 8 elites, seed 42, CPU, batch size 1.
- Native dataset reset followed by `_set_state` and `_set_goal_state`; no zero-completion adapter added.
- StandardScaler fit on all non-NaN action/proprio/state data. Recorded goal images are supplied by the native dataset evaluator, while subsequent observations come from the simulator.
- Historical selection rule: identify eligible rows, use seed 42 to sample 50 positions from `len(valid)-1`, then sort rows. The smoke uses the first two of that selection, not a separately sampled pair.

## Observed result

- Eligible starting rows: 1,869,611.
- Smoke rows: 150187 and 159883; episodes 1235 and 1316; start steps 36 and 129.
- Both environments completed all 50 steps. The solver returned [2, 5, 10] action plans at each of two replans; executed actions had shape [2, 2] with finite values.
- Native success flags: [true, false], or 1/2. This is only a tiny reduced-budget integration result, not a success-rate estimate or reproduction of historical 88%.
- All 50 executed action batches and CEM elite-cost summaries are retained in closed_loop_trace.json. The complete 50-row selection, episode IDs and start steps are in selection.json.

## Remaining limits

Warnings were preserved: Gymnasium reported an observation outside its declared space and an input-array cast; pkg_resources emitted a deprecation warning.

The observation-space warning was diagnosed in `runs/closed-loop-002`, code `dc8275f`, by observing native step outputs without modifying them. Both environments' position and angle coordinates remained in bounds over 50 steps each. Only signed agent velocities violated the declared lower bound of zero: env 0 had 26/14 violations on x/y velocity; env 1 had 16/30. Observation dtype matched float64. These velocities occur in proprio coordinates 2/3 and state coordinates 5/6. Native source declares [0,512] for those coordinates despite returning signed physical velocity. No clipping, physics edits or space changes were applied. All executed actions matched run 001 exactly (maximum absolute difference 0). This diagnoses the warning in these trajectories, not all possible simulator behavior.

The old result log contains configuration and success flags but no sampled rows. The newly saved rows reproduce the inspected sampler on the verified current dataset; they cannot establish the exact rows or data bytes used for the historical result. Original checkpoint-saving dependencies also remain unknown.

Full CPU protocol is configured in `configs/baseline_full_cpu.json` (50 contexts, CEM 256/16/64); a 1,200-second wall limit bounds the run. Track predicted latent goal distance, actual terminal latent distance and physical task quality separately in subsequent research diagnostics; the CEM elite mean is not the final plan's predicted cost.

## Re-run

```sh
.venv-replay/bin/python releases/345fa33/scripts/smoke_legacy_checkpoint.py \
  --checkpoint checkpoints/lewm/lewm_baseline_frozen_object.ckpt \
  --source releases/889331b/vendor/lewm-9d2b2c0 \
  --compat-vit440 --data data/lewm/pusht_expert_train.h5 \
  --closed-loop --output runs/closed-loop-NEW
```
