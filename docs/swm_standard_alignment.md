# 与 stable-worldmodel 标准 Cube 评测的对齐

2026-10-11。状态：版本源码对比、官方配置核对和适用性分析已完成；**标准基准评测已完成并验收**（S1：36/50；S2：35/50；分层与配对结果见原版飞书主文档，证据 runs/cube-swm-standard-evidence-001）。本文区分三类内容：来源事实（带出处）、我们的测量、我们的推断。

## 1. 我们实际用的是什么

仿真环境、CEM 规划器和评测器都来自 stable-worldmodel（SWM）**0.0.6**（PyPI 发布于 2026-03-16），模型来自 `quentinll/lewm-cube`（SHA256 见 `cube_expanded_protocol.md`）。PyPI 当前最新是 **0.1.1**（2026-06-06）；平台论文 [stable-worldmodel](https://arxiv.org/abs/2605.21800) 对应 0.1.x。

## 2. SWM 0.0.6 与 0.1.1 的差异（源码对比）

对比两个版本的 wheel（只读，未执行）：

| 部分 | 结论 |
|-|-|
| Cube 环境 `envs/ogbench/cube_env.py` | 只新增一个 `side` 相机，多视角渲染改为遍历所有相机。动力学、重置、成功判定（每个方块与目标距离 ≤0.04 m）**未改**。 |
| CEM `solver/cem.py` | 重构为主：加入回调、dtype 处理，模型若实现 Actionable 可从 actor 热启动。采样、top-k、均值/方差更新**未见数值改动**；两版都**不裁剪动作**。 |
| 数据集评测 `world.py` → `world/world.py` | **目标帧改了。** 0.0.6 调用 `load_chunk(ep, start, start+offset)` 并取最后一行，切片为左闭右开，目标是 **start+24**；0.1.1 改为 `load_chunk(ep, start, start+offset+1)`，目标是 **start+25**。成功判定两版都是“预算内任意时刻成功即算成功”。 |
| 其余 | 新增大量环境、模型（`wm/lewm`、`pldm`、`tdmpc2` 等）、`planning/` 和数据格式模块，与 Cube 评测路径无直接关系。 |

我们的 `InclusiveGoalDataset` 适配器把目标改成 start+25，**与 0.1.1 的行为一致**。官方 0.0.6 原样运行用的是 start+24。

## 3. 官方 Cube 标准评测设置

来源：[le-wm `config/eval/cube.yaml`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/eval/cube.yaml) 与 `config/eval/solver/cem.yaml`（commit `8edfeb3`），以及 LeWM 论文附录 D、F.1。

| 项目 | 官方设置 |
|-|-|
| 场景 | `ogbench/cube_single_expert`，seed 42 随机抽 50 个（episode, 起点），**不排除起点已成功的** |
| 初始化 | 用数据集 qpos/qvel 设状态，目标方块位置取目标帧的特权位置 |
| 目标 | 同一 episode 的 start + 25 |
| 预算 | 50 个原始动作 |
| 规划 | horizon 5 块 × 5 步 = 25 步；receding horizon 5 块，即每执行 25 步重规划一次，共两次 |
| CEM | 300 条候选 × 30 轮，top 30，方差 1，GPU |
| 终止与成功 | `terminate_at_goal: True`：方块进入 4 cm 即终止，计为成功 |

两处官方来源不一致：论文附录 D 写 Cube 用 **10** 轮 CEM，repo 配置是 **30** 轮；论文附录 F.1 写 TwoRoom 目标在 100 步后、预算 150 步，repo 的 `tworoom.yaml` 是 25 / 50。以哪一个为准尚未确认。我们与 repo 一致（30 轮）。

## 4. 为什么这样设（来源 vs 推断）

- **目标取同一条专家轨迹 25 步之后**：论文给出的理由是“保证目标可达，且与数据集动力学一致”（LeWM 附录 F.1）。
- **CEM 与 MPC 参数**：论文说沿用 DINO-WM 的设置（附录 D）。
- **4 cm 阈值**：来自 OGBench Cube 环境本身的成功判定（`_compute_successes`），不是 LeWM 新定的。
- **预算 50 = 目标距离的 2 倍、任意时刻成功、到达即停**：论文没有解释。推断：留出一次重规划和纠错的余量，并沿用目标条件强化学习“到达即成功”的惯例。
- **50 个场景、seed 42**：论文没有解释。推断：沿用 DINO-WM 的评测规模，控制 GPU 规划成本。

## 5. 这个标准适不适合我们的问题

我们要回答的是：**机器人选错动作时，是哪一环出了问题（候选、预测、表征或打分）？** 标准评测的目标是给出可比较的总体成功率，两者用途不同。

**适合的部分**
- 目标一定可达，所以“没得挑”不会是因为目标根本做不到。
- 与 LeWM、DINO-WM 等使用同一环境和成功判定，结果可以对照。

**不适合直接用于诊断的部分**

1. **起点已成功的场景会抬高成功率。**（我们的测量）在我们抽的 300 个 episode 中，107 个（36%）一开始就已在 4 cm 内。按官方规则它们直接计为成功，不需要任何正确的动作选择。诊断时必须排除或分层报告；这也是我们只用 193 个非平凡场景的原因。
2. **闭环重规划加“任意时刻成功”会掩盖排序错误。**（来源 + 我们的测量）ARC-Bench 报告频繁重规划会掩盖动作排序错误；我们的数据里，改用“途中到过即成功”后，预测打分的成功数从 75 变成 89，其中 14 个是到了又离开。要看清某一次规划有没有选错，需要开环、固定终点。
3. **规划在优化的东西和评测判定的东西不一样。**（推断，待测）CEM 最小化的是第 25 步想象画面与目标**整幅画面**的特征距离，目标画面里包含机械臂的姿态；成功判定只看**方块位置**是否在 4 cm 内，不看机械臂、也不看方块朝向。方块放对了但机械臂姿态不同的候选，可能被打分惩罚。这和“看了真实结果也选错”那一类直接相关，也与 Criterion-Aligned Auxiliary Losses（arXiv 2610.01224）的出发点一致。
4. **50 个场景太少。**（推断）成功率的 95% 区间宽度大约为 ±14 个百分点，不足以检测我们关心的十几个百分点的差异。
5. **版本造成的目标帧差 1 步。**（来源）0.0.6 原样运行用 start+24，0.1.x 用 start+25。用不同版本得到的数字不能直接比较。

**结论（推断）**：标准评测适合作为**基准锚点**，用来确认我们的流程能复现官方成功率，并给出与文献可比的数字；不适合作为诊断协议。诊断协议（开环、单次规划、第 25 步终点、排除起点已成功、固定候选）是有意偏离，两者都要报告，并在文中写明差异。第 3 点是新的可检验问题：用“只看方块位置”的打分与“整幅画面特征”的打分对照，可以直接测量这种不一致有多大。

## 6. 已完成：标准基准评测（CPU，HPC）

目的：在官方设置下锚定成功率，并量化目标帧 +24 / +25 的影响。两组用同一批 50 个官方场景（seed 42 抽样）和同一 CEM 种子，**不投影动作**（与官方一致），只改目标帧：

| 组 | 目标帧 | 对应 |
|-|-|-|
| S1 | start+24（`--goal-endpoint native`） | SWM 0.0.6 原样，LeWM 论文时期 |
| S2 | start+25（`--goal-endpoint inclusive`） | SWM 0.1.x 行为 |

```bash
.venv-replay/bin/python research/scripts/eval_cube_cpu.py --root . --output runs/cube-swm-standard-s1-001 --num-eval 50 --profile pilot --action-bounds native --goal-endpoint native
.venv-replay/bin/python research/scripts/eval_cube_cpu.py --root . --output runs/cube-swm-standard-s2-001 --num-eval 50 --profile pilot --action-bounds native --goal-endpoint inclusive
```

预计每组约 25 分钟（30 场景的同配置运行耗时 13–16 分钟）。报告：总体成功率；按“起点已成功 / 未成功”分层的成功率；首次成功步数；S1 与 S2 的配对差。与先前 30 场景结果（原生动作 20/30、投影动作 21/30）不做未配对比较。

与 GPU 官方结果的差异来源仍包括设备（CPU）和随机数实现，结果只作为本流程的锚点，不声称数值复现官方论文。
