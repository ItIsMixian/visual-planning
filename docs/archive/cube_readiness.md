# Cube readiness — 2026-10-09

**Current status: action-bounded rerun completed on the same 30 scenes: 21/30 (70.0%), including 12/21 initially outside the 4 cm goal region; 0/7500 executed action components out of bounds.** See [bounded rerun report](cube_action_bounds.md). The earlier [unbounded pilot](cube_pilot_30.md) remains the paired control (20/30). The [two-scene smoke test](cube_first_eval.md) and notes below are historical preparation records, superseded by these completed evaluations.

CPU-only Jupyter job 6193, node b-10-184. No GPU allocation or learned-model evaluation.

- Official Cube archive: 46,184,624,478 bytes; SHA-256 3725d6a01abd492164441ef0a27e588f52b94a118fab56b96987b1a34a6c2600. Dataset revision 02a19a67a0dc8c9d6215f89c19e0a597691e152a.
- LeWM weights downloaded and verified; model revision b0747c5002e86d2ce8f3cd8178004b97524c587d. Model forward not yet tested. DINO Cube checkpoint not deployed.
- Extracted HDF5: 101,942,558,720 bytes; 2,010,000 frames, 10,000 episodes.
- Original audit failed because it omitted `import hdf5plugin`. Existing plugin 7.1.0 restores reading. All fields first/last samples readable; all episode offsets/lengths form contiguous coverage. This is not a full semantic audit.
- Replay environment dependencies installed: mujoco 3.3.7, dm_control 1.0.34, ogbench 1.2.1, PyOpenGL 3.1.10. Full versions stored with each run.
- OSMesa unavailable; EGL with LIBGL_ALWAYS_SOFTWARE=1 and EGL_PLATFORM=surfaceless produced renders on CPU. EGL destructor warnings occurred after output; check resource cleanup before sustained evaluation.
- Run `cube-read-replay-005`: A-B-A replay at rows 0, 20100, 2009799, five raw actions each; same reset seed 42, qpos/qvel restoration, target from row+25; termination-at-goal disabled explicitly for the check. State maximum differences 0, 1.5543122344752192e-15, 0. Repeated image maximum differences all zero.
- Initial render versus dataset pixel MAE: 0.1644, 0.1701, 0.1597 on 0–255 scale; 224×224×3. Small differences exist, so do not claim exact dataset trajectory reproduction.

Evidence on HPC: runs/cube-assets-20261009-001 and runs/cube-read-replay-002 through 005. Failed attempts retained. Script hashes, package versions, structural data report, and replay result stored with run 005.

Next: preserve the reusable probe in source control with provenance, confirm model-loading/normalization and action timing contracts, then learned-model smoke evaluation. No success-rate result exists for Cube yet.

## Resumption: model integration attempted

- Reconnected after desktop reboot; CPU job 6193 initially remained running with about 43 minutes left.
- Existing replay environment has stable-worldmodel 0.0.6 and no installed stable-pretraining distribution. Its public wm module lacks the newer loader referenced by the official eval entry point.
- Cloned official galilai-group/stable-worldmodel and stable-pretraining repositories on HPC for source inspection. Exact revisions should be recovered from runs/cube-model-probe-001/source.json before reuse.
- Confirmed checkpoint config: ViT tiny, 224 images, patch size 14, 192 latent dimensions, 25-dimensional action block (five consecutive five-dimensional actions).
- Saved a CPU-only strict-load and real-data rollout probe at runs/cube-model-probe-001/check.py. It records source revisions, package versions, configuration and failure. The first run failed before weight loading: the extracted official vit_hf factory annotation required nn in its execution namespace.
- Attempted a corrected fresh run cube-model-probe-002 with torch.nn bound, but execution was NOT confirmed. The OOD editor reported its log absent, terminal stopped responding, reload returned stream timeout, and Connect to Jupyter returned a 500 Proxy Error. Controlled tabs subsequently disappeared. Do not assume run 002 exists or passed; inspect persisted files first.
- No Cube model forward or task success result verified in this resumption. No GPU requested; no existing results overwritten.
