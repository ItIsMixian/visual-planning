# Status — 2026-10-07

Current result: full CPU LeWM evaluation completed with **45/50 successes (90%)**, CEM 256/16/64, approximately 496 seconds, no GPU. See `docs/baseline_cpu_result.md`. Complete evidence has been downloaded and checksum-verified locally.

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

1. Static checkpoint inspection, synthetic forward and four-context real-data preprocessing/rollout contract checks completed. See `provenance/legacy_checkpoint.md` and `docs/real_data_validation.md`.
2. Full pinned LeWM CPU evaluation is complete. Exact historical equivalence is not established; retain this run as the new environment baseline.
3. Integrate DINO-WM using an explicit adapter; verify normalization, proprioception, horizons and data split equivalence.
4. Extend replay coverage. The observed Gymnasium warning is traced to signed velocities versus a nonnegative declared bound; all 50 evaluated trajectories had in-range positions and angles.

No GPU evaluation or new method training has been performed. Historical 88% and current CPU 90% are separate measurements.

## Session close and checkpoint inspection

- OOD login was restored through the existing NYU account. The dashboard now reports CPU job 5678 Completed; its one-hour allocation ended.
- Local `runs/checkpoint-inspect-001` records a non-executing inspection of the frozen baseline checkpoint. The hash and dependency inventory are documented in provenance.
- Resume remote work by launching another CPU-only Jupyter session. Existing scratch artifacts should be checked from that session before reuse. No checkpoint upload or runtime forward test was completed in this inspection step.

## Resumed CPU checkpoint check

- New CPU Jupyter job 5683 on b-10-180, requested one hour, 0 GPUs. Scratch project directory remains available.
- Uploaded frozen checkpoint; SHA-256 validated before full-object load.
- `checkpoint-smoke-001` failed at missing ViT configuration field; retained.
- `checkpoint-smoke-002` passed encode/predict with 14 logged instance-only compatibility repairs, code `f1e2d4d`. Both outputs have shape [1, 1, 192] with finite predictions.
- Historical source remains unchanged in releases/889331b/vendor; the probe does not alter the active research symlink.
- Real PushT preprocessing and multi-candidate rollout checks subsequently passed in `runs/real-data-probe-001`, code `f30e678`. Batch/single maximum cost difference 7.6294e-05; manual cost difference 0. Four fixed contexts only, no CEM optimization or simulator performance measurement.
- Native policy/CEM/simulator integration subsequently passed in `runs/closed-loop-001`, code `345fa33`: two contexts, 50 steps each, two replans, reduced CEM 32/3/8. Success flags [true, false] are smoke results only. The complete 50-row sample selection is saved. See `docs/closed_loop_validation.md`.
- Observation warning diagnosed by `closed-loop-002`; auditing leaves action trajectories unchanged (max difference 0).
- Full protocol completed in `baseline-full-cpu-001`, code `65c907d`, within its 20-minute CPU limit. Local evidence: `runs/hpc-evidence-20261007/` (Git-ignored).
- Next: connect DINO-WM through an explicit data adapter and instrument the three diagnostic metrics. No GPU work has been started.
