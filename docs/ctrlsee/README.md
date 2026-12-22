# Ctrl + See

NYU Computer Vision · Fall 2026 · Team 20

How often would a planner change its choice if it could score the outcomes of the same actions in replay? This code reconstructs the fixed-candidate analyses in the course report. The CPU workflow reads saved scores, predicted displacements and terminal cost components. It needs no account, model downloads or simulator.

## Reproduce the report

Use Python 3.13 and an unpacked team archive. In the directory containing `MANIFEST.json`, run

```sh
python -m pip install -r requirements.txt
python -m visual_planning.ctrlsee reproduce --out review
```

Skip installation if the four packages are already available. Choose a new output directory for each run. For an offline unit test, run `python -m unittest discover -s tests -p "test_ctrlsee.py"`.

| Output | Contents |
| --- | --- |
| `review/tables/` | Twelve CSVs checked against the original tables, plus a verification record |
| `review/figures/` | Vector figures for rank agreement and two replay examples |
| `review/run.json` | Status, revision, package versions, seed, draw count, code and input checksums, output hashes or failure reason |

The bundle contains course research data. Keep it within the course team until sharing rights are confirmed. The Git checkout contains code, tests and a hash inventory. It excludes the private inputs.

## What is checked

Numbering follows the integrated report. The two archived audit plots differ from the final typeset graphics. Figures 1–3 and Tables 1–3 come from a separate study with its own data. The report source package includes the additional same-outcome check for Table 8.

| Report evidence | Reproduction boundary |
| --- | --- |
| Search comparison (Section 3) | Checks the arithmetic of two rows transcribed from the team presentation. Search logs, intervals, images and the order follow-up come from the other authors. No individual trials are inferred. |
| Table 4 and Fig. 4 | Picks minimum-cost candidates, counts successes and available solutions, compares models on matched scenes and computes rank correlations. The sensitivity check removes the final mean and the zero plan. |
| Table 5 | Verifies all 300 displacement choices. For C-JEPA, checks native, weighted and visual-only success flags on 105 held-out scenes under both criteria, using predicted and replayed features. The portable data contain archived outcomes for the total-score, random and shuffled controls. |
| Table 6 | Checks both archived selectors against the same physical outcomes after auxiliary image recoloring. |
| Fig. 5 and two-plan comparison | Verifies the recorded poses, mixed outcomes, choices and velocity ablation. The plot uses two archived examples. |
| Table 7 | Recomputes all four proposal combinations and paired effects. In LL, LC, CL and CC, the first letter denotes the generator of the 32 draws, the second the source of the final mean. |
| Agent Log | Checks the corrected choices and costs against the earlier independent reference. The failed run is excluded. |

The five banks cover PushT with LeWM (PL) and C-JEPA (PC), Cube with LeWM (CL) and JEPA-WMs (CJ), and TwoRooms with LeWM (TL). Each cost tensor has axes `scene × mode × candidate × step`. P uses free predictions, T uses true history, E uses replay. Time points are 5, 10, 15, 20 and 25. Candidate indices 60 and 61 denote the final mean and the zero plan. A separate 34-plan exchange uses index 32 for the mean.

The paired bootstrap samples whole source demonstrations or episodes with replacement, preserving their scene counts. It uses 10,000 multinomial draws and seed 3072. The intervals use the 2.5th and 97.5th percentiles. Shared scenes across models count once when comparing them.

## Rebuild from private records

This optional path requires the original run folders, both external archives and the pose export listed in [SOURCE-MAP.md](SOURCE-MAP.md). Supply paths to the local files.

```sh
python -m visual_planning.ctrlsee rebuild --runs RUNS --cube CUBE_ZIP --examples OFFLINE_JSON --test CJEPA_ZIP --out rebuilt
python -m visual_planning.ctrlsee reproduce --inputs rebuilt --out checked
```

Rebuilding reads the 210 proposal files, derives all 420 exchange rows and checks them against the archived choices. It integrates the stored PushT actions, checks the edge model's selections from saved positions, matches C-JEPA visual slots, and verifies the shuffled and 20 random partitions with their saved weights. The total-score control remains a recorded decision. No model or weights are fitted. The original archives stay read-only.

## From a research checkout

Install the report dependencies from `docs/ctrlsee/requirements.txt` and the project with `python -m pip install -e .`. Run `python -m visual_planning.ctrlsee reproduce --bundle UNPACKED_ARCHIVE --out NEW_DIR`. To refresh the team package, run `python scripts/package_ctrlsee.py --assets UNPACKED_ARCHIVE --out NEW_FILE.zip`. Packaging accepts only the score files and reference tables listed in `docs/ctrlsee/inputs.json`. The file hashes keep the numerical references independent of any regenerated results.
