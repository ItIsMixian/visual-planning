# Team 20 · Section 4 · Zeyin Sun

This directory accompanies Section 4 of the Ctrl + See report. Bill is the name used in the original working notes. The paper sources are the standalone contribution before team editing. The team PDF is authoritative for the final wording and numbering.

## Verify the published comparisons

Run from this directory with Python 3.9 or newer.

```sh
python repro/summary_check.py
python repro/test_check.py
```

The first command uses only the standard library. Compare its output with [expected.txt](repro/expected.txt). The tests require NumPy and SciPy. See [the reproduction guide](repro/README.md) for archive checks and the TeX build.

| Report | Experimental source under experiments/ | Evidence |
| --- | --- | --- |
| 4.1 Cube-double coverage and selection | wm_decision_failure_c_v1/{generate_candidate_pools,replay_candidate_pools,score_candidate_pools,run_confirmation_integrated,coverage}.py | [Coverage](evidence/coverage.csv) and [paired outcomes](evidence/paired_checks.csv) |
| 4.2 Image intervention | wm_decision_failure_c_v1/{diag2,softdiag,summ,softsum,check_edges}.py | [Archived checks](evidence/recomputed.txt) include both CPU comparisons |
| 4.3 PushT history | wm_history_drift_causal_v1/analysis/aggregate_confirmation.py and history_science_audit_v1/audit_pusht_candidate_pool_round2.py | 85 demonstrations × 3 seeds, 237 covered pools |
| 4.3 Execution and replanning | pusht_top1_mean_v1/analyze_2x2.py and pusht_first25_rank_v1/finalize_attribution.py | [Execution counts](evidence/recomputed.txt) for 100 starts and the overlapping subset of 40 |

## Source and access

The [manifest](evidence/source_manifest.csv) records SHA-256 before path changes and whether an earlier inventory independently records the same digest. Identical copies shared by rendering and scoring were consolidated. The archived pools, planner and history studies predate this course analysis. The matched image comparison and evidence checks are described in the [Agent Log](handoff/AGENT_LOG.md).

The historical scripts require the original worktree layout, local path guards, frozen configurations, external model implementations, checkpoints and private inputs. They cannot run end to end from this checkout alone. In an authorized archive environment, SECTION4_RESEARCH_ROOT points to the parent containing the ASID project and the two PushT diagnosis directories. SECTION4_DINOV2_WEIGHTS points to the DINOv2 ViT-S/14 weights. Use the original guarded worktrees and fresh output locations for reruns. No private images, per-scene archives, credentials or weights are included.
