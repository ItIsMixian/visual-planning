# Research repository rules

- Do not add AI author or co-author credits to commits, including Co-Authored-By trailers for AI tools.

- Keep one implementation per operation; represent experimental variants with configuration.
- Do not edit vendored/official baseline code in place. Record its commit and implement explicit adapters.
- Do not add machine-specific absolute paths, credentials, datasets, checkpoints, environments, or generated figures to Git.
- A run must use a fresh output directory and record configuration, code revision/dirty status, package versions, input provenance, and success/failure.
- Never silently overwrite results or silently change seeds, data splits, action units, normalization, horizons, or reset semantics.
- Preserve separation between historical results, hypotheses, new measurements, and conclusions.
- Reused code requires provenance and focused correctness tests. Do not migrate the entire legacy tree.
- Smoke tests use CPU. GPU work requires a specific experiment and budget.
- HPC access uses JupyterLab by default. Prefer relaunching a previous CPU-only interactive session with the portal's refresh/relaunch button; enable JupyterLab when creating a new session. Submit independent CPU batch jobs from that session when needed.
- Keep methods independent of plotting and infrastructure. Add dependencies only for the active workflow.
