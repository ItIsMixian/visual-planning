# Why Does DINO-WM Choose the Wrong Action?

This branch contains our DINO-WM experiments: a failure diagnosis on three tasks, and a test of encoder fine-tuning on Cube.

## Summary

- **Cube: scoring is a main weakness.** In 10.3% of held-out scenes, a successful candidate was available, but DINO-WM chose a failed one both with its own predictions and with the real outcomes. The rate is 9.4% for JEPA-WMs, which also uses a frozen DINOv2 encoder, and 2.8% for LeWM, which trains its encoder end to end.
- **PushT: DINO-WM selects well.** It picks a successful action in 15 to 20 percentage points more scenes than LeWM.
- **TwoRoom: the candidates are the limit.** Almost all failures are scenes in which no candidate succeeds.
- **Fine-tuning the encoder improved selection with real outcomes on Cube.** After one epoch, success rose by 4.0 points [+2.0, +6.3]. With the model's own predictions, the change was inconclusive: +0.3 points [−3.4, +4.0].

All intervals are 95% bootstrap intervals.

## Method

Every scene has 62 fixed candidate action sequences of 25 steps. Each sequence was executed in the simulator, so we know which ones succeed. The model scores each candidate by the distance between its final features and the goal features. The candidate with the lowest score is selected. We score the same candidates in three ways:

| Score | Final features come from |
|---|---|
| **P** (prediction) | the model's own rollout, as in normal planning |
| **T** (true history) | the model's last prediction step, with real frames as history |
| **E** (real outcome) | the real final frame, with no prediction |

Each scene then falls into one of four groups:

| Group | Meaning |
|---|---|
| Success | P selects a successful candidate |
| No candidate | none of the 62 candidates succeeds |
| Prediction error | P fails, E succeeds |
| Scoring error | a successful candidate exists, but P and E both fail |

These groups classify single scenes. The `main` branch reports net gaps between success counts instead, so its numbers differ. For example, on the PushT development set E corrects 14 failures of P and spoils 7 successes. That gives 14 prediction errors here and a prediction gap of 7 there.

**Models.** Cube and TwoRoom use the DINO-WM weights released with [Point-LeWM](https://github.com/fafraob/point-lewm), which take no proprioception. PushT uses the official `dino_wm_pusht` weights from [jepa-wms](https://github.com/facebookresearch/jepa-wms). Its score includes the proprioception of the goal state, which is privileged information.

**Statistics.** Intervals use 10,000 bootstrap draws with seed 42. We resample scenes, except on the PushT held-out sets, where we resample the 21 source demonstrations.

## Results

### Failure diagnosis

Number of held-out scenes in each group. The LeWM and JEPA-WMs rows are the team's shared baselines on the same scenes and candidates. We recomputed the LeWM rows from the shared release.

| Task | Model | Scenes | Success | No candidate | Prediction error | Scoring error |
|---|---|---:|---:|---:|---:|---:|
| Cube | **DINO-WM** | 351 | 134 (38.2%) | 147 | 34 (9.7%) | **36 (10.3%)** |
| | JEPA-WMs | 351 | 130 (37.0%) | 147 | 41 (11.7%) | 33 (9.4%) |
| | LeWM | 351 | 145 (41.3%) | 147 | 49 (14.0%) | 10 (2.8%) |
| PushT, clean | **DINO-WM** | 105 | 91 (86.7%) | 5 | 7 (6.7%) | 2 (1.9%) |
| | JEPA-WMs | 105 | 90 (85.7%) | 5 | 7 (6.7%) | 3 (2.9%) |
| | LeWM | 105 | 70 (66.7%) | 5 | 26 (24.8%) | 4 (3.8%) |
| PushT, noisy | **DINO-WM** | 210 | 164 (78.1%) | 24 | 16 (7.6%) | 6 (2.9%) |
| | JEPA-WMs | 210 | 156 (74.3%) | 24 | 25 (11.9%) | 5 (2.4%) |
| | LeWM | 210 | 124 (59.0%) | 24 | 52 (24.8%) | 10 (4.8%) |
| TwoRoom | **DINO-WM** | 300 | 197 (65.7%) | 95 | 4 (1.3%) | 4 (1.3%) |
| | LeWM | 300 | 192 (64.0%) | 95 | 0 | 13 (4.3%) |

The development sets show the same pattern for DINO-WM:

| Task | Scenes | Success | No candidate | Prediction error | Scoring error |
|---|---:|---:|---:|---:|---:|
| Cube | 193 | 76 (39.4%) | 78 | 17 (8.8%) | 22 (11.4%) |
| PushT | 300 | 268 (89.3%) | 12 | 14 (4.7%) | 6 (2.0%) |
| TwoRoom | 274 | 194 (70.8%) | 80 | 0 | 0 |

DINO-WM success rate on the held-out sets (%):

| Task | P | T | E | E − P (points) |
|---|---|---|---|---|
| Cube | 38.2 [33.0, 43.3] | 42.2 [37.0, 47.3] | 44.4 [39.3, 49.6] | +6.3 [+2.6, +10.0] |
| PushT, clean | 86.7 [79.0, 93.3] | 91.4 [85.7, 96.2] | 90.5 [84.8, 95.2] | +3.8 [−2.9, +11.4] |
| PushT, noisy | 78.1 [69.5, 85.7] | 81.9 [74.8, 88.6] | 82.9 [75.2, 89.5] | +4.8 [0.0, +10.0] |
| TwoRoom | 65.7 [60.3, 71.0] | 66.3 [61.0, 71.7] | 67.0 [61.7, 72.3] | +1.3 [+0.3, +2.7] |

DINO-WM minus LeWM, paired by scene (points). The shared release has no per-scene LeWM selections for Cube, so Cube is not included.

| Task | P | E |
|---|---|---|
| PushT, development | +15.0 [+10.3, +20.0] | +4.0 [+1.0, +7.3] |
| PushT, clean | +20.0 [+10.5, +29.5] | +2.9 [−3.8, +10.5] |
| PushT, noisy | +19.0 [+11.0, +26.7] | +4.8 [−0.5, +10.0] |
| TwoRoom, held-out | +1.7 [0.0, +3.3] | +3.0 [+1.3, +5.0] |

### Encoder fine-tuning on Cube

We asked whether training the encoder on interaction data reduces scoring errors. Both arms start from the same released checkpoint and use the same data, seed, batch size (128) and predictor learning rate (1e-3).

- **Frozen:** the DINOv2 encoder stays fixed. Three epochs completed.
- **Fine-tuned:** the encoder trains with learning rate 1e-7. The representation collapsed in epoch 2, so we stopped the run and evaluated epoch 1.

Results on the 351 held-out Cube scenes:

| Checkpoint | P (%) | T (%) | E (%) | Prediction error | Scoring error | E wrong, candidate exists |
|---|---:|---:|---:|---:|---:|---:|
| Released | 38.2 | 42.2 | 44.4 | 34 | 36 | 48 |
| Frozen, epoch 1 | 39.3 | 42.5 | 44.4 | 33 | 33 | 48 |
| Frozen, epoch 3 | 37.9 | 42.5 | 44.4 | 33 | 38 | 48 |
| **Fine-tuned, epoch 1** | 39.6 | 47.0 | 48.4 | 38 | 27 | 34 |

Fine-tuned minus frozen, both at epoch 1:

| Metric | Difference |
|---|---|
| P success | +0.3 points [−3.4, +4.0] |
| T success | +4.6 points [+1.4, +8.0] |
| E success | +4.0 points [+2.0, +6.3] |
| Scoring error | −1.7 points [−4.3, +0.9] |
| P ranking AUROC | −0.006 [−0.017, +0.006] |
| E ranking AUROC | +0.016 [+0.008, +0.023] |

**Why did the gain not clearly carry over to prediction?** The predictor became less accurate relative to the new features. We divide its error by the error of a prediction that nothing moves. At step 5, this relative error is 0.58 for the fine-tuned model and 0.32 for the frozen model. At step 25, it is 0.48 and 0.25. The predictor may not have caught up with the changing encoder. We have not tested this explanation.

**Collapse.** We compare the features with those of the pretrained encoder. We stop when the effective rank ratio, or the mean of the per-dimension standard deviation ratios, falls below 0.5.

| Fine-tuned encoder | Effective rank ratio | Standard deviation ratio | Collapsed |
|---|---:|---:|---|
| Epoch 1 | 0.77 | 1.36 | no |
| Epoch 2 | 0.19 | 0.25 | yes |

The validation loss fell to 0.002 in the collapsed epoch, so a low loss alone does not show a better model. In a short test with learning rate 1e-6, the encoder collapsed within 1,273 steps.

## Limitations

- The comparison between models is not causal. They differ in predictor, size, training data and score, not only in the encoder.
- Fine-tuning used one seed and one task.
- The candidates come from a planner guided by LeWM. The results describe selection among fixed candidates, not closed-loop success of DINO-WM.
- The training episodes of the released Cube and TwoRoom weights are not listed, so overlap with our scenes cannot be excluded.
- In a small closed-loop check, the agent met the success criterion at step 15 in 0 of 3 PushT scenes and 2 of 3 TwoRoom scenes. The check uses 16 fixed candidates and only shows that the interface works.

**Next step:** keep the fine-tuned encoder fixed and continue to train only the predictor. This tests whether the predictor can use the improved features.

## Code

| File in `scripts/` | Purpose |
|---|---|
| `download_diagnostic_dataset.py` | download and verify the candidate scenes |
| `diagnose_dinowm_release.py` | compute P, T and E scores |
| `dinowm_model_adapter.py`, `dinowm_official_adapter.py` | load the released and the official weights |
| `summarize_dinowm_release.py`, `cluster_statistics.py` | groups, success rates and intervals |
| `compare_checkpoints.py`, `analyze_ranking.py` | paired comparison, AUROC and relative error |
| `train_cube_encoder.sh`, `train_dinowm_swm.py` | frozen and fine-tuned training |
| `probe_dinowm_encoder_drift.py` | collapse check |
| `check_dinowm_closed_loop.py`, `planar_replay.py` | small closed-loop check |

## Reproduce

Use Python 3.10. The diagnosis runs on CPU. Training needs a GPU; the fine-tuned arm used roughly 69 GiB of GPU memory.

```bash
pip install -r requirements.txt
python -m pytest -q tests

git clone https://github.com/fafraob/point-lewm repos/point-lewm
git -C repos/point-lewm checkout 1b5a90e
git clone https://github.com/facebookresearch/jepa-wms repos/jepa-wms
git -C repos/jepa-wms checkout 13cf1d9
git clone https://github.com/facebookresearch/dinov2 checkpoints/torch_home/hub/facebookresearch_dinov2_main
git -C checkpoints/torch_home/hub/facebookresearch_dinov2_main checkout 7764ea0
```

Download the weights. For Cube and TwoRoom, keep the whole `dino-wm/` folder, because the loader also reads its configuration and normalization files.

| Weights | Source | SHA-256 (first 12) |
|---|---|---|
| Cube | [fafraob/point-cloud-ogb-cube](https://huggingface.co/fafraob/point-cloud-ogb-cube), `dino-wm/` | `f1c103a876be` |
| TwoRoom | [fafraob/point-cloud-tworoom](https://huggingface.co/fafraob/point-cloud-tworoom), `dino-wm/` | `55f9010d4760` |
| PushT | [facebook/jepa-wms](https://huggingface.co/facebook/jepa-wms), `dino_wm_pusht.pth.tar` | `8ec9cb05f228` |

```text
checkpoints/
├── ogb-cube/dino-wm/      hydra.yaml, swm_h5_norm_stats.json, checkpoints/model_latest.pth
├── tworoom/dino-wm/       same files
├── jepa-wms/              dino_wm_pusht.pth.tar
└── torch_home/hub/
    ├── facebookresearch_dinov2_main/
    └── checkpoints/       dinov2_vits14_pretrain.pth
```

The candidate scenes are in the team's private Hugging Face dataset, so the download needs access. Every run needs a new output directory.

```bash
python scripts/download_diagnostic_dataset.py --revision 51c1deffebda015a735011e9f76a74c8641ac927 \
  --cohorts cube_heldout_v2 --output data/diagnostics

python scripts/diagnose_dinowm_release.py --source repos/point-lewm --run-dir checkpoints/ogb-cube/dino-wm \
  --torch-hub-dir checkpoints/torch_home/hub --cohort data/diagnostics/cube_heldout_v2 --kind cube_v2 \
  --output runs/cube/shard-0

python scripts/summarize_dinowm_release.py --cohort data/diagnostics/cube_heldout_v2 --kind cube_v2 \
  --runs runs/cube/shard-0 --output runs/cube-summary/summary.json --scenes runs/cube-summary/scenes.jsonl
```

For the Cube development set, replace `cube_heldout_v2` with `cube_development_v2`. For PushT and TwoRoom, use `--kind planar` and change these arguments:

| Cohorts | Diagnosis | Summary |
|---|---|---|
| `tworoom_development`, `tworoom_heldout` | `--run-dir checkpoints/tworoom/dino-wm` | |
| `pusht_development` | `--weights official --source repos/jepa-wms --run-dir checkpoints/jepa-wms --checkpoint dino_wm_pusht.pth.tar` | |
| `pusht_clean_val` | same as `pusht_development` | `--cluster-key episode` |
| `pusht_noisy_val` | same as `pusht_development` | `--cluster-key original_episode` |

Fine-tuning uses `cube_single_expert.h5` from [quentinll/lewm-cube](https://huggingface.co/datasets/quentinll/lewm-cube) at revision `02a19a6`:

```bash
export POINT_LEWM=$PWD/repos/point-lewm SWM_H5_DIR=$PWD/data/lewm TORCH_HOME=$PWD/checkpoints/torch_home
export WARM_START=$PWD/checkpoints/ogb-cube/dino-wm/checkpoints/model_latest.pth
scripts/train_cube_encoder.sh runs/frozen false
scripts/train_cube_encoder.sh runs/finetuned true 1e-7
```

The training script does not check for collapse. Run this check when each epoch is saved, and stop the training by hand if it reports `"collapse": true`:

```bash
python scripts/probe_dinowm_encoder_drift.py --source repos/point-lewm --run-dir checkpoints/ogb-cube/dino-wm \
  --torch-hub-dir checkpoints/torch_home/hub --checkpoint runs/finetuned/checkpoints/model_1.pth \
  --cohort data/diagnostics/cube_heldout_v2 --output runs/finetuned/drift-1.json
```

To evaluate an epoch, run the diagnosis with `--run-dir runs/finetuned --checkpoint model_1.pth`.

Large outputs, weights and data are not stored in Git.
