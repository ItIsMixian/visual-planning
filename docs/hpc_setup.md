# HPC 环境搭建（从零复现本仓库的 Cube CPU 设置）

面向新加入的同学。目标：在 NYU HPC 上搭出与本仓库 Cube 实验相同的目录、依赖、官方代码版本、数据和权重，然后能直接运行 `scripts/` 里的入口。全部是 CPU 流程；GPU 工作需要单独的实验计划和预算（见 `AGENTS.md`）。

## 0. 约定

所有路径都相对一个工作根目录，下文记作 `$VP_ROOT`。原作者使用 `/scratch/<NetID>/visual_planning_2026fa`，换成你自己的 NetID：

```bash
export VP_ROOT=/scratch/$USER/visual_planning_2026fa
```

目录布局（脚本按这个布局查找文件，不要改名）：

```
$VP_ROOT/
  research/                 本仓库（git clone 到这里）
  repos/le-wm/              官方代码，固定 commit，只读
  repos/stable-worldmodel/
  repos/stable-pretraining/
  data/lewm/ogbench/cube_single_expert.h5
  data/lewm/pusht_expert_train.h5        （PushT 才需要）
  checkpoints/lewm/hf_cube/{config.json,weights.pt}
  .venv-replay/             Python 3.10 虚拟环境
  runs/<run-id>/            每次运行一个新目录，不覆盖
```

数据、权重、虚拟环境、官方仓库和 `runs/` 都不进 Git（见 `.gitignore`）。

## 1. 打开会话

默认用 OOD 门户的 **JupyterLab**。优先在门户里对上一次的 CPU 交互会话点“重新启动”；新建会话时勾选启用 JupyterLab。只申请 CPU。独立的批量任务从这个会话里用 `sbatch` 提交（见第 6 节）。

## 2. 克隆本仓库与官方代码

```bash
mkdir -p $VP_ROOT/repos $VP_ROOT/data/lewm/ogbench $VP_ROOT/checkpoints/lewm/hf_cube $VP_ROOT/runs
git clone <本仓库地址> $VP_ROOT/research

cd $VP_ROOT/repos
git clone https://github.com/lucas-maes/le-wm.git && git -C le-wm checkout 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac
git clone https://github.com/galilai-group/stable-worldmodel.git && git -C stable-worldmodel checkout 21446f1ede6d5284e981bd7b47f432b994e6d812
git clone https://github.com/galilai-group/stable-pretraining.git && git -C stable-pretraining checkout ab836bf699a2be712dfcf980a5eb70d36391e876
```

这三个 commit 来自 Cube 运行记录 `sources.json`。脚本运行时会把实际 commit 和是否有未提交改动写进每个 run 目录；**不要在这些官方仓库里改代码**，需要改行为时在 `scripts/` 写适配器。

## 3. Python 环境

```bash
cd $VP_ROOT
python3.10 -m venv .venv-replay
.venv-replay/bin/python -m pip install --upgrade pip
.venv-replay/bin/python -m pip install -r research/requirements-cube-cpu.lock.txt
.venv-replay/bin/python -m pip install -e research --no-deps
```

`requirements-cube-cpu.lock.txt` 是 Cube 运行时在 HPC 上实际解析出的完整依赖（含 `torch==2.14.1+cpu`、`stable-worldmodel==0.0.6`、`mujoco==3.3.7`）。注意：仿真和评测用的是 PyPI 上的 SWM **0.0.6**，不是第 2 步克隆的源码；源码只用于加载官方模型定义。0.0.6 与新版 0.1.x 的差异见 `docs/swm_standard_alignment.md`。

`requirements-replay.txt` 是早期 PushT 回放用的较宽松版本，只做 PushT 时可用它。

## 4. 数据与权重

本项目用到两类数据：

1. **原始训练数据与官方权重**（本节下表）：公开发布在 Hugging Face。诊断开发集的场景就是从这些数据里抽的，起点和目标画面、LeWM 的动作归一化统计也来自这里，复现 LeWM 结果时需要。
2. **我们自己生成的诊断数据**（见本节最后的“诊断用的共享场景库”）：每个场景的 62 条候选、全部真实回放，以及三个任务的留出集。已完整发布至私有组织数据集 `ctrl-see-lab/visual-planning-diagnostics`（约20.06 GB）。固定版本、逐文件哈希和下载命令见[诊断数据下载说明](diagnostic_data.md)。

接入新模型做诊断时，场景、候选和回放一律使用第 2 类，不要从原始数据重新抽场景或重新生成候选。

原始数据和官方权重都来自 Hugging Face，下载后核对 SHA256。

| 文件 | 来源（固定版本） | SHA256 |
|-|-|-|
| `cube_single_expert.tar.zst`（约 46 GB，解压后 HDF5 约 102 GB） | 数据集 `quentinll/lewm-cube`，revision `02a19a67a0dc8c9d6215f89c19e0a597691e152a` | `3725d6a01abd492164441ef0a27e588f52b94a118fab56b96987b1a34a6c2600` |
| `weights.pt`、`config.json` | 模型 `quentinll/lewm-cube`，revision `b0747c5002e86d2ce8f3cd8178004b97524c587d` | `weights.pt`：`2839a907362f403f9136383016e91774373a295d958ae75121791f22a9fddf89` |
| `pusht_expert_train.h5.zst`（PushT 才需要） | 数据集 `quentinll/lewm-pusht` | 下载后与 HF 页面的 LFS SHA256 核对 |
| `tworoom.tar.zst`（TwoRoom 才需要） | 数据集 `quentinll/lewm-tworooms` | 下载后与 HF 页面的 LFS SHA256 核对 |
| PushT、TwoRoom 的 LeWM 官方权重 | 模型 `quentinll/lewm-pusht`、`quentinll/lewm-tworooms` | 下载后与 HF 页面的 LFS SHA256 核对 |

```bash
cd $VP_ROOT
.venv-replay/bin/huggingface-cli download quentinll/lewm-cube --repo-type dataset --revision 02a19a67a0dc8c9d6215f89c19e0a597691e152a --local-dir data/lewm/_download
sha256sum data/lewm/_download/cube_single_expert.tar.zst
tar --use-compress-program=unzstd -xf data/lewm/_download/cube_single_expert.tar.zst -C data/lewm/ogbench

.venv-replay/bin/huggingface-cli download quentinll/lewm-cube --revision b0747c5002e86d2ce8f3cd8178004b97524c587d --local-dir checkpoints/lewm/hf_cube
sha256sum checkpoints/lewm/hf_cube/weights.pt
```

解压后确认路径是 `data/lewm/ogbench/cube_single_expert.h5`；如果压缩包内带了子目录，移动到这个位置。`scripts/cube_model_adapter.py` 加载权重前会检查上面的 SHA256，不一致会直接报错。读取 HDF5 需要 `import hdf5plugin`（锁定文件已包含）。

历史 PushT 基线用的旧 checkpoint 不在公开渠道，见 `provenance/legacy_checkpoint.md`；诊断统一使用官方权重，不需要这份文件。

### 诊断用的共享场景库

以下目录都在用户的 HPC 工作根目录 `runs/` 下（目录名取自运行记录，以 HPC 上的实际内容为准）。

**共享方式（计划）**：由用户上传到私有 Hugging Face 数据集仓库，并把队友加为成员；仓库名创建后填入此处。队友用自己的 token 下载，不使用用户的 token：

```bash
cd $VP_ROOT
.venv-replay/bin/hf auth login        # 粘贴自己的 token（读权限即可）
.venv-replay/bin/hf download <私有数据集仓库名> --repo-type dataset --local-dir runs/shared-banks
```

下载后按仓库里附带的哈希清单逐个核对，目录结构保持与下表一致。

关于登录提示：`hf auth login` 询问 “Add token as git credential?” 时选 `n` 即可。我们只用 `hf` 命令和 `huggingface_hub` 上传、下载，用不到 git 凭据。如果选了 `y`，会出现 “Cannot authenticate through git-credential as no helper is defined” 的红字，可以忽略，登录本身已经成功；不要按提示运行 `git config --global credential.helper store`，它会把所有网站（包括 GitHub）的凭据以明文存在共享集群的家目录里。

| 任务 / 集合 | 场景数 | 目录 |
|-|-|-|
| Cube 开发集（v2 回放） | 193 | `runs/cube-v2-development-002` |
| Cube 留出集（v2 回放） | 351 | `runs/cube-v2-heldout-003` |
| PushT 开发集（修正重置后的回放） | 300 | `runs/lewm-pusht-diagnostic-002` |
| PushT 留出集，干净 val | 105（21 条示范） | 数据 `runs/pusht-val-preparation-001`，候选与回放 `runs/lewm-pusht-val-diagnostic-003` |
| PushT 留出集，加噪 val | 210（21 条示范） | 数据与协议 `runs/pusht-val-noise-bank-001`；候选与回放 `runs/lewm-pusht-val-noise-001` |
| TwoRoom 开发集 | 274 | `runs/lewm-tworooms-diagnostic-001` |
| TwoRoom 留出集 | 300 | `runs/lewm-tworoom-heldout-diagnostic-001` |

Cube 旧回放（非 v2）、作废的 136 个新场景、PushT 对训练起点重新加噪的数据都不再使用。

## 5. 自检

```bash
cd $VP_ROOT/research
../.venv-replay/bin/python -m unittest discover -s tests -v
```

部分测试需要 torch，会在缺少依赖时跳过。然后做一次小规模冒烟评测（输出目录必须不存在）：

```bash
cd $VP_ROOT
.venv-replay/bin/python research/scripts/eval_cube_cpu.py --root . --output runs/smoke-$(date +%Y%m%d)-001 --num-eval 2 --profile smoke --no-video
```

## 6. 提交 CPU 批量任务的注意事项

以下来自原作者在 Cube 实验中遇到的问题（`docs/archive/cube193_execution.md`）：

- 从 Jupyter 会话里直接 `sbatch` 时，会话继承的 `SLURM_GET_USER_ENV=1`、`SLURM_EXPORT_ENV=NONE` 会让任务在进入 Python 前被挂起（`user_env_retrieval_failed_requeued_held`）。提交前清掉继承的 `SLURM_*`、`SBATCH_*`、`SRUN_*` 变量，并显式加 `--export=ALL`。
- 长任务加 `--requeue`，脚本按已保存的批次断点续跑；`run_cube_*.py` 会检查 `SLURM_RESTART_COUNT`，重排超过 3 次即停止。
- 共享目录是 NFS；多个节点同时写同一个队列文件时出现过完成记录不可见的问题。优先用固定分片（每个场景只属于一个分片），不要多节点共享一个任务队列。

提交模板（按需改资源）：

```bash
env -u SLURM_GET_USER_ENV -u SLURM_EXPORT_ENV $(env | awk -F= '/^(SLURM|SBATCH|SRUN)_/{print "-u " $1}') \
  sbatch --export=ALL --requeue --cpus-per-task=4 --mem=8G --time=03:00:00 \
  --wrap "cd $VP_ROOT && .venv-replay/bin/python research/scripts/<入口>.py <参数>"
```

## 7. 运行规则（摘自 `AGENTS.md`）

- 每次运行使用新的输出目录，并记录配置、代码版本与是否有未提交改动、依赖版本、输入来源和成功或失败。
- 不悄悄改种子、数据划分、动作单位、归一化、规划长度或重置方式。
- 历史结果、假设、新测量和结论分开写。
