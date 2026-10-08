# Historical LeWM checkpoint

Artifact: `lewm_baseline_seed3072/lewm_baseline_frozen_object.ckpt`

- Size: 72,353,978 bytes.
- SHA-256: `fdc3ca3e336dc475ce9c2be6116893213fe53c30f345e291eec8a962b1acaa06`.
- Format: PyTorch ZIP containing a pickled full model, not a standalone state dictionary.
- Static inventory: `jepa.JEPA`; `module.ARPredictor`, `Attention`, `ConditionalBlock`, `Embedder`, `FeedForward`, `MLP`, `Transformer`; PyTorch classes; Transformers ViT classes including `ViTSelfAttention`.
- No PI-LTC-specific GLOBAL reference was found. This is an opcode observation, not proof of the training procedure.
- The stored Transformers version field inspected previously was null; the saving environment and originating Git revision remain unknown.

## Candidate source, not established training provenance

Legacy Git commit `9d2b2c03f302f9030c83b5b8c194792c1b10cd8c` contains the referenced local classes. Its JEPA code includes the explicit goal-embedding sample dimension and supports plain ARPredictor outputs. The earlier `d6475e6` JEPA differs in goal broadcasting and rollout code, so choosing an older revision just to exclude DCA additions would silently change evaluation behavior.

The later `0280131` changes to these two files concern DisentangledARPredictor gate variants; that class does not appear in the inspected checkpoint. This does not establish numerical equivalence of complete evaluation pipelines.

Do not copy the current legacy evaluation script: it imports PI-LTC interventions and broad compatibility patches, and contains CUDA assumptions. Keep baseline loading in an explicit adapter and preserve source revision/hashes. Any compatibility change must be logged and tested rather than applied globally.

## Evaluation contract

`configs/legacy_pusht_eval.json` preserves the historical 50-episode, seed-42, CEM 256-candidate / 16-iteration / 64-elite protocol. The reported 88% is historical evidence only. Current legacy defaults (300 / 30 / 30) must not replace it.

Before reproduction, verify the exact episode/start-row selection, action normalization statistics and stacking, ImageNet image preprocessing, reset/goal callables, and package API versions. The new replay audit's zero-completed hidden velocities are a separate diagnostic protocol; do not insert them into historical evaluation without labeling the change.

## Reproduce the static inspection

```sh
python scripts/inspect_checkpoint.py --checkpoint /external/path/lewm_baseline_frozen_object.ckpt --output runs/checkpoint-inspect-NEW
```

The script uses only the Python standard library, never deserializes the model, refuses an existing run directory, and records script hash, Git status, Python version, checkpoint hash and GLOBAL references. STACK_GLOBAL references, if present, are explicitly counted as unresolved.

## CPU runtime validation — 2026-10-07

HPC CPU job 5683, node b-10-180; no GPU. The uploaded checkpoint passed the expected SHA-256 check. Historical jepa.py/module.py bytes from the candidate commit were used unchanged, with per-file hashes enforced by the probe.

- `runs/checkpoint-smoke-001`: full-object load succeeded; encode failed because Transformers 4.40.2 expected `ViTConfig.output_attentions` while the saved object had `_output_attentions`. Failure retained.
- `runs/checkpoint-smoke-002`: passed with `--compat-vit440`. The adapter acts on the loaded instance only, without changing global library classes or vendored source.
- Logged repairs: output_attentions=false from the stored underscored value, missing torchscript=false from the 4.40.2 default, and 12 missing ViT attention dropout modules replaced by Identity after checking saved dropout probability was zero. This adapter is evaluation-only.
- Synthetic zero image: 224 x 224, action input dimension 10. Encode and one-step prediction each returned `[1, 1, 192]`; prediction values were finite.
- Environment: existing CPU replay environment plus transformers==4.40.2 and einops==0.8.1. Complete installed distribution versions are saved in each run's environment.json; deployment.json links each run to its script revision.

Invocation, from the HPC research root (paths outside Git):

```sh
.venv-replay/bin/python releases/f1e2d4d/scripts/smoke_legacy_checkpoint.py \
  --checkpoint checkpoints/lewm/lewm_baseline_frozen_object.ckpt \
  --source releases/889331b/vendor/lewm-9d2b2c0 \
  --compat-vit440 --output runs/checkpoint-smoke-NEW
```

This establishes CPU load/encode/predict compatibility for synthetic input. It does not validate planning rollout, real-data preprocessing, historical numerical equivalence, or task success rate. The saving environment and training-source revision remain unknown.
