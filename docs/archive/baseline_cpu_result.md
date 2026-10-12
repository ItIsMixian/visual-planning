# Local legacy LeWM checkpoint: full CPU evaluation

**45/50 successes (90%)**, measured on 2026-10-07 in the prepared NYU HPC CPU environment. Run `baseline-full-cpu-001`, code `65c907d`. This is a new baseline measurement; the historical result was 44/50 (88%), and the two-point difference is not evidence of improvement.

## Protocol and resource use

| Item | Value |
| --- | --- |
| Checkpoint | Hash-pinned lewm_baseline_frozen_object.ckpt |
| Data | Verified official lewm-pusht expert train HDF5 |
| Contexts / seed | 50 / 42; all rows saved in selection.json |
| CEM samples / iterations / elites | 256 / 16 / 64 |
| Horizon / receding horizon / action block | 5 / 5 / 5 |
| Goal offset / evaluation steps | 25 / 50 |
| Compute | CPU, 4 torch threads, no GPU |
| Wall limit / observed elapsed | 1,200 s / approximately 496.15 s |
| CEM solve times | 231.6598 s and 225.9077 s |

The native stable-worldmodel policy, solver and dataset evaluator ran unchanged, apart from transparent output auditing. The checkpoint uses the explicitly logged, instance-only ViT compatibility adapter. Reset uses native dataset behavior and the historical state/goal callables; no hidden-velocity completion or action clipping was added.

## Checks on the completed run

- 50 action batches across 50 environments, giving 2,500 environment steps and two replans per environment.
- Executed action array shape [50,50,2], all finite; observed range approximately [-0.58456,0.96146], all within [-1,1].
- All 100 state/proprio field audits contain 50 steps. No position or angle bounds violations were recorded.
- The observed bounds warnings concern signed velocities whose declared lower bound is incorrectly zero. Original values and declarations were retained. Input casting and pkg_resources deprecation warnings were also preserved.
- Unsuccessful context rows: 216281, 1015425, 1054375, 1627801, 1933212. These identify useful diagnostic cases, not a model-bottleneck conclusion.

Runtime versions: torch 2.14.1+cpu, torchvision 0.29.1+cpu, transformers 4.40.2, stable-worldmodel 0.0.6, gymnasium 1.3.0, numpy 2.2.6, scikit-learn 1.7.2 and pymunk 7.2.0. Complete environment and source-file hashes are retained with the run.

## Evidence and reproducibility limits

HPC artifacts are under `runs/baseline-full-cpu-001/`. A downloaded backup is available locally under the Git-ignored `runs/hpc-evidence-20261007/runs/baseline-full-cpu-001/`, including result, selection, scalers, all executed actions, CEM summaries, warnings, source hashes, environment and compute budget.

The 90-file evidence archive was verified after download:

`SHA-256 2d1835997148356489d8cfed554051bd2535d1a30b2344a7e5d389f11193d19d`

The original training environment and exact old evaluation rows/data bytes remain unknown. CPU and historical GPU numerical paths may differ. Therefore 90% should be cited as this run's result, not exact reproduction or improved performance. New research still needs separate predicted latent distance, actual terminal latent distance and physical task-quality measurements.

Success here is the native evaluator's accumulated success: a context counts if it reaches the success condition at any point within the 50-step budget. It is not a terminal-step-only success rate. Contexts were sampled from `pusht_expert_train.h5`; their separation from the checkpoint's training episodes has not been established. This result must not be described as a verified held-out score or an official-checkpoint reproduction.

For comparison only, the [LeWorldModel paper, v3, Appendix G Table 5](https://arxiv.org/html/2603.19312v3) reports 96.0 ± 2.83 for LeWM over three training seeds on the same 50 PushT trajectories, with a 25-step goal and 50-step planning budget. Matching these headline settings does not establish equivalence of checkpoints, selected contexts, or implementation. The local historical 88%, this run's 90%, and the paper's result are distinct measurements.

## Re-run

```sh
timeout -s INT -k 15 1200 .venv-replay/bin/python -u \
  releases/65c907d/scripts/smoke_legacy_checkpoint.py \
  --checkpoint checkpoints/lewm/lewm_baseline_frozen_object.ckpt \
  --source releases/889331b/vendor/lewm-9d2b2c0 \
  --compat-vit440 --data data/lewm/pusht_expert_train.h5 \
  --closed-loop --closed-loop-config releases/65c907d/configs/baseline_full_cpu.json \
  --output runs/baseline-full-cpu-NEW
```
