# PushT baseline input and rollout validation

Measured on CPU in HPC job 5683, node b-10-180. Run: `runs/real-data-probe-001`; code: `f30e678`. The checkpoint and unchanged historical model source use the hashes in `provenance/legacy_checkpoint.md`. The explicit ViT 4.40.2 adapter is enabled.

## Protocol

- Recorded context rows: 0, 1000, 10000, 100000; goals at row +25, checked against episode boundaries.
- Fit sklearn StandardScaler on all 2,336,736 action rows without NaN, matching the inspected legacy evaluation rule. Full statistics, action-array hash, image-sample hash and file size are in `preprocessing.json`.
- Raw image layout: uint8 RGB 224x224. Scale by 1/255, apply ImageNet mean/std, resize to 224 as in legacy evaluation. Compare torchvision output with independent tensor arithmetic.
- Normalize each 2D action, group five consecutive x/y pairs into 10D model inputs, and use five such blocks. Verify reshape ordering and normalization round-trip.
- Four candidates per context: recorded actions, reversed action order, dataset-mean actions, duplicate of recorded actions. These are diagnostic inputs, not optimized plans.
- Evaluate four contexts together, each context/candidate separately, and with candidate order permuted. Compare the model's planning cost to independently calculated squared terminal-latent distance to the encoded recorded goal.

## Result

All assertions passed:

| Check | Observed |
| --- | --- |
| Rollout shape | [4 contexts, 4 candidates, 6 latent states, 192 dimensions] |
| Finite rollout and costs | Passed |
| Batch versus single maximum absolute cost difference | 7.62939453125e-05 |
| Manual versus model cost maximum absolute difference | 0 |
| Image preprocessing maximum absolute difference | 7.152557373046875e-07 |
| Duplicate candidates and reordered candidates | Passed tolerance checks |

Batch comparisons use rtol=1e-5 and atol=1e-4. The six latent states include the initial observation and five predicted transitions.

## Interpretation and next boundary

This verifies the tested tensor layouts, preprocessing arithmetic and candidate batching behavior. It does not measure simulator outcomes, CEM optimization, closed-loop success, or equivalence to the unknown original training environment. Four fixed contexts are smoke coverage, not a representative performance sample. The real-data probe uses recorded goal images; simulator-rendered goal handling still needs end-to-end validation.

Before historical success-rate reproduction, freeze the exact episode/start-row selection and use the actual stable-worldmodel policy/CEM entry point. The inspected legacy sampler uses `rng.choice(len(valid_indices) - 1, ...)`, excluding the last eligible row; preserve and label that historical behavior when reproducing it rather than silently fixing it. Keep the separate zero-completed replay protocol out of that reproduction unless explicitly declared.

## Re-run

```sh
.venv-replay/bin/python releases/f30e678/scripts/smoke_legacy_checkpoint.py \
  --checkpoint checkpoints/lewm/lewm_baseline_frozen_object.ckpt \
  --source releases/889331b/vendor/lewm-9d2b2c0 \
  --compat-vit440 --data data/lewm/pusht_expert_train.h5 \
  --output runs/real-data-probe-NEW
```

Each run retains configuration, environment, model/source hashes, compatibility repairs and result/failure. `deployment.json` records the uploaded Git revision. Generated runs and external weights/data remain outside Git.
