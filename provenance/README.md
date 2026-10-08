# Reuse provenance

`src/visual_planning/pusht_replay.py` originated as an unchanged copy of legacy `pusht_counterfactual.py`, source SHA-256 `6f7c93808a00624459bf91e88e7cd69eff3d1c52df1844affd937b8209facd28`. A tested episode-metadata lookup was subsequently added. It contains only NumPy helpers; no trained model or PI-LTC intervention is imported.

`legacy_reuse_manifest.json` records original source paths, hashes and historical protocol. The replay CLI adapts reset ordering and A-B-A checking from legacy `scripts/build_pusht_planner_landscape_h5.py`, without migrating its training/sidecar pipeline.

The first six tests in `tests/test_replay_helpers.py` are copied from legacy `tests/test_pusht_pi_ltc.py`; only the import path changes. They test helper semantics, not simulator equivalence.
