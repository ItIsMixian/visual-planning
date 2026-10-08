# Status — 2026-10-07

## Verified

- HPC CPU session 5678, node b-10-186; no GPU allocated.
- Official PushT archive downloaded and verified against Hugging Face LFS SHA-256, then zstd-tested and decompressed (46,300,921,856 bytes).
- Required HDF5 fields and first/last samples readable. This is not a full semantic dataset audit.
- Eight local helper tests passed.
- Remote `runs/replay-audit-001` failed because the original CLI assumed per-frame episode metadata. Failure retained.
- Commit `7f39f7a` fixes episode lookup. `runs/replay-audit-002` passed A-B-A determinism for rows 0, 1000, 10000 and 100000; row 100 skipped because its goal crosses an episode boundary. Repeated final states and rendered images match exactly in these four cases.
- Initial-context pixel MAE is approximately 0.35–0.42 (0–255 pixel scale). Hidden block velocities are zero-completed, not reconstructed. No claim of original trajectory equivalence.

## Deployment

Local Git is the source of truth. HPC root: `/scratch/yw9299/visual_planning_2026fa`.

- `releases/<commit>/`: immutable source snapshots uploaded as `git archive`.
- `research`: symlink to the selected release.
- `runs/<run-id>/`: config, environment, code metadata, deployment commit, results/failures.
- `data/`, `checkpoints/`, `repos/`, `.venv-data/`, `.venv-replay/`: external artifacts.

## Next

1. Static checkpoint inspection completed; see `provenance/legacy_checkpoint.md`. Runtime load/forward compatibility is still unverified.
2. Reproduce the historical LeWM evaluation with pinned CEM 256/16/64, not current defaults.
3. Integrate DINO-WM using an explicit adapter; verify normalization, proprioception, horizons and data split equivalence.
4. Extend replay coverage and investigate the Gymnasium observation-space warning before treating this as a full simulator compatibility certification.

No GPU evaluation, new method training, or baseline success-rate reproduction has been performed in this setup.

## Session close and checkpoint inspection

- OOD login was restored through the existing NYU account. The dashboard now reports CPU job 5678 Completed; its one-hour allocation ended.
- Local `runs/checkpoint-inspect-001` records a non-executing inspection of the frozen baseline checkpoint. The hash and dependency inventory are documented in provenance.
- Resume remote work by launching another CPU-only Jupyter session. Existing scratch artifacts should be checked from that session before reuse. No checkpoint upload or runtime forward test was completed in this inspection step.
