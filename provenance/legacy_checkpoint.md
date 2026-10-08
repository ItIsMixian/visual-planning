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

The script uses only the Python standard library, never deserializes the model, refuses an existing run directory, and records script hash, Git status, Python version, checkpoint hash and GLOBAL references. STACK_GLOBAL references, if present, are explicitly counted as unresolved. Runtime import/load/forward compatibility remains unverified.
