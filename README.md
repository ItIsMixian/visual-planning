# Diagnosing Failures in Visual World Model Planning

**Team 20, Ctrl + See** · NYU CSCI-GA 2271 Computer Vision, Fall 2026

A visual world model predicts how a scene will change after an action. A planner uses these predictions to choose what to do. When the robot fails, the success rate does not tell us why. The planner may never have found a good action, or the model may have rejected one.

This project separates these cases. We execute competing plans from the same starting state and ask: **would the model choose better if it could see the real outcomes?**

## Approach

In the main experiment, every scene has a fixed list of candidate plans. We execute all of them in the simulator, so we know which ones succeed. The model then ranks the same list with the same score from two different inputs:

- **Prediction:** the model imagines each outcome, as in normal planning.
- **Replay:** the model scores the real final observation of each plan.

This splits the number of failures into three terms:

| Term | Definition | What could reduce it |
|---|---|---|
| No solution | scenes − scenes with a solution | better search |
| Prediction gap | replay successes − prediction successes | better prediction |
| Scoring gap | scenes with a solution − replay successes | better features or a better score |

The prediction gap is a net change: replay corrects some choices and spoils others. For LeWM on PushT, it corrects 59 and spoils 19, so the gap is 40.

We study LeWM, C-JEPA, JEPA-WMs and DINO-WM on PushT, Cube and TwoRoom.

## Main results

### 1. The bottleneck depends on the model and the task

Number of scenes with a successful choice, on 62 shared candidates per scene (development scenes):

| Task | Model | Scenes | Prediction | Replay | Solution exists | Prediction gap | Scoring gap |
|---|---|---:|---:|---:|---:|---:|---:|
| PushT | LeWM | 300 | 223 | 263 | 288 | **40** | 25 |
| | C-JEPA | 300 | 238 | 251 | 288 | 13 | **37** |
| | DINO-WM* | 300 | 268 | 275 | 288 | 7 | 13 |
| Cube | LeWM | 193 | 79 | 108 | 115 | **29** | 7 |
| | JEPA-WMs | 193 | 72 | 91 | 115 | 19 | **24** |
| | DINO-WM* | 193 | 76 | 91 | 115 | 15 | **24** |
| TwoRoom | LeWM | 274 | 183 | 184 | 194 | 1 | 10 |
| | DINO-WM* | 274 | 194 | 194 | 194 | 0 | 0 |

When a solution exists, LeWM loses more successes to prediction than to scoring on PushT and Cube. C-JEPA on PushT, and both models with frozen DINOv2 features on Cube, lose more to scoring. In TwoRoom, most failures have no successful candidate.

\* From the [`DINO-WM`](https://github.com/ItIsMixian/visual-planning/tree/DINO-WM) branch, on the same scenes and candidates. On PushT, the scores of C-JEPA and DINO-WM also use the position and velocity of the pusher in the goal state, which is privileged information. LeWM scores images only.

### 2. Targeted fixes help on fixed candidates

- **LeWM on PushT:** we add a check that compares the motion implied by the actions with the motion required by the goal image. Successful choices rise from 223 to 272 of 300.
- **C-JEPA on PushT:** we learn a weight for each part of the score. The pusher position gets the largest weight, and the velocity weight is effectively zero. Successful choices rise from 79 to 91 of 105 on separate test scenes.

### 3. The planner changes the result

These three studies use their own candidate lists, not the 62 shared candidates above.

- **Search:** repeating each action for five steps during the search raises JEPA-WM from 83 to 93 successes on 100 PushT starts. DINO-WM goes from 90 to 91, which is within noise.
- **Coverage:** on a harder two-cube task, only 6 of 20 candidate lists contain a solution. Better ranking alone cannot fix the other 14.
- **Source of candidates:** replacing one plan in a list can reverse which model looks better. On 105 PushT starts, we replaced LeWM's final plan with C-JEPA's and kept the other 33 plans. The difference between C-JEPA and LeWM moved from −1 to +26 successes.

### 4. Better replay scores did not clearly carry over to prediction

On the `DINO-WM` branch, we fine-tuned the encoder on Cube for one epoch. Compared with a frozen encoder on 351 held-out scenes, success with replay rose by 4.0 percentage points (95% interval [+2.0, +6.3]). The change in success with prediction was inconclusive (+0.3 points [−3.4, +4.0]). The encoder collapsed in the second epoch, so longer training needs a safeguard.

**Takeaway:** the ability to predict outcomes and the ability to choose between actions should be evaluated separately. To compare two models, we also need to know who proposed the candidates.

## Branches

| Branch | Contents |
|---|---|
| `main` | Shared scenes, evaluation protocol and cross-model analysis for LeWM, C-JEPA and JEPA-WMs, with the code that checks the report tables |
| [`DINO-WM`](https://github.com/ItIsMixian/visual-planning/tree/DINO-WM) | Standalone DINO-WM study: diagnosis on development and held-out scenes of all three tasks, and the encoder fine-tuning test. It has its own README and a separate Git history |

## Repository structure

| Path | Contents |
|---|---|
| [`src/visual_planning/ctrlsee/`](src/visual_planning/ctrlsee) | analysis code for the report tables and figures |
| [`scripts/`](scripts) | model adapters, data preparation, evaluation and statistics |
| [`configs/`](configs) | experiment settings |
| [`runs/`](runs) | code and settings of individual experiments, without outputs |
| [`tests/`](tests) | CPU tests |
| [`docs/`](docs) | setup guides and working notes, mostly in Chinese; older notes describe the project at that time |

## Run the checks

The public tests use synthetic inputs. They need no GPU, data or model weights.

```bash
python -m pip install -r docs/ctrlsee/requirements.txt
python -m pip install -e .
python -m unittest discover -s tests -p "test_ctrlsee.py"
```

With access to the private team archive, this command recomputes the result tables and figures from the saved scores:

```bash
python -m visual_planning.ctrlsee reproduce --bundle UNPACKED_ARCHIVE --out NEW_DIR
```

See the [reproduction guide](docs/ctrlsee/README.md) for its scope and the [source map](docs/ctrlsee/SOURCE-MAP.md) for the origin of each result. The search and two-cube results come from separate team studies, and their raw logs are not in this repository. Data, weights and run outputs are stored outside Git.

Depending on the experiment, cluster scripts read `VP_SLURM_ACCOUNT` (allocation), `VP_PYTORCH_LAUNCHER` (path of the PyTorch launcher) and `VP_EXPECTED_USER` (job owner for the C-JEPA evaluation).

## Limitations

- Most results describe a choice among fixed candidates. The two targeted fixes have not been tested in closed-loop planning.
- The models differ in more than one component, so differences between them are not causal evidence about the encoder.
- The analyses are exploratory, and the fine-tuning test uses one seed.

## License notice

`scripts/cjepa_legacy_position.py` contains a helper from Transformers v4.40.2 under the [Apache License 2.0](third_party/transformers/LICENSE).
