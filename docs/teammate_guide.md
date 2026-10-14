# 队友工作说明：把新模型接入诊断

适用于队友 A（DINO-WM）与队友 B（Delta-JEPA）。目标：把自己负责的模型接入现有诊断流程，在与官方 LeWM **完全相同**的场景、候选动作和真实回放上做三种评分，使结果能按场景与 LeWM 配对比较。

研究背景和已有结论见[研究主文档（飞书）](https://my.feishu.cn/docx/F6Hbdy6X3orr0Ax5tBpc55EDnJb)；运行规则见仓库根目录的 `AGENTS.md`。

## 三种评分

| 记号 | 名称 | 终点特征从哪来 |
|-|-|-|
| P | 想象结果（模型平时的做法） | 模型从起点一步步自己往后推演 |
| T | 真实历史 | 每一步都用真实历史替换，只让模型预测最后一步 |
| E | 真实结果 | 直接编码执行后的真实画面，没有预测误差 |

每个场景对 62 条候选分别按 P、T、E 排序，记录各自选中的候选是否成功。T、E 用到执行后才知道的信息，只用于诊断。

## 第 0 步：环境与代码

- 按 [hpc_setup.md](hpc_setup.md) 搭好 HPC 环境（JupyterLab CPU 会话、依赖锁定、官方代码固定 commit、数据与权重核对 SHA256）。
- 提交批量任务时清除继承的 `SLURM_*`、`SBATCH_*`、`SRUN_*` 变量并加 `--export=ALL`（见 hpc_setup 第 6 节）。
- 共享场景库和真实回放将通过私有 Hugging Face 数据集仓库分发：注册 Hugging Face 账号并告诉用户用户名，等用户把你加为成员后，按 [hpc_setup.md](hpc_setup.md) 第 4 节“诊断用的共享场景库”下载并核对哈希。用自己的 token 登录，不要使用别人的 token。

## 第 1 步：先复现 LeWM（验收自己的环境）

用现成的 LeWM 适配器（`scripts/cube_model_adapter.py`、`scripts/diagnose_lewm_planar.py`、`scripts/score_lewm_cube_v2.py`），在自己的环境中每个任务跑约 10 个场景。三种评分各自选中的候选编号和成功标签必须与用户的结果**完全一致**。对上之后再接自己的模型；之后若出现偏差，只可能来自模型本身或适配器。

## 第 2 步：编写模型适配器

- 参照 `scripts/cube_model_adapter.py`（LeWM）、`scripts/cjepa_model_adapter.py`（C-JEPA）、`scripts/jepawms_model_adapter.py`（JEPA-WMs）。需要提供：图像编码、给定历史与动作的推演、模型原生评分、每一步用真实历史替换的推演（T 需要）。
- **不修改官方代码**，用适配器接入；记录官方代码 commit 与权重哈希。
- 候选按环境原始动作单位存储，适配器按**本模型**的归一化方式转换，不能沿用 LeWM 的统计量。
- 写明本模型是否使用本体状态，以及评分是否用到目标的本体状态（若用到，属特权信息，须在结果中标注）。

## 第 3 步：上场前三项检查

1. 契约测试：批量与单条评分一致；关闭历史替换时，结果与自由推演完全一致。
2. 预测误差：在真实轨迹上明显好于“画面不动”基线。
3. 成功率证据：在 CPU 上抽查 3–5 个场景的完整 CEM 闭环，成功与否与该权重来源报告的量级大致相符。

DINO-WM 是 patch 模型，先在 CPU 上测速（1 个场景 × 62 条候选），再估算全量资源。

## 第 4 步：正式诊断

开发集和留出集都要做。所有模型共用同一批场景、候选和真实回放，**不得用自己的模型重新生成候选**，也不重新仿真。

| 任务 | 开发集 | 留出集 |
|-|-|-|
| Cube | 193 个场景（使用 Cube **v2** 回放） | 351 个场景（使用 Cube **v2** 回放） |
| PushT | 300 个场景（使用修正重置后的回放） | 21 条 val 示范：干净 105 个场景 + 加噪 210 个场景 |
| TwoRoom | 274 个场景 | 300 个场景 |

共享库在 HPC 上的位置见 [hpc_setup.md](hpc_setup.md) 第 4 节“诊断用的共享场景库”。

- 目标为起点后第 25 步，在第 25 步判定成功；同分取成功平均值；成功标准与四类划分沿用主诊断协议。
- 统计按场景做配对 bootstrap 10,000 次；PushT 留出集按 21 条示范聚类（工具在 `src/visual_planning/cluster_statistics.py`）。

## 第 5 步：各自模型的注意点

- **队友 A，DINO-WM**：Cube、TwoRoom 用第三方权重 `fafraob/point-cloud-{ogb-cube,tworoom}` 下的 `dino-wm/`（官方 dino_wm 代码加载，不用本体状态，动作归一化见其 `swm_h5_norm_stats.json`）。PushT 用官方权重（dino_wm 的 OSF，或 `facebook/jepa-wms` 的 `dino_wm_pusht`）；官方版本使用本体状态，须核查评分是否用到目标的本体状态。PushT 上第三方与官方权重可以互相对照。
- **队友 B，Delta-JEPA**：三个任务都用 `fafraob/point-cloud-*` 下的 `image-delta-jepa/`（ViT-tiny 从头训练、RGB 输入），按 `fafraob/point-lewm` 仓库的说明用 SWM 的 `load_pretrained` 加载。第三方权重都以 LeWM 发布的原始图像数据训练，episode 与我们的数据一致。

## 第 6 步：交付

- 结果文件：每个场景一行，包含场景编号、P／T／E 各自选中的候选编号与成功与否，以及各候选的三种评分值；附运行元数据（配置、代码版本与是否有未提交改动、依赖版本、输入哈希、成功或失败）。
- 交给用户汇总；不直接修改研究主文档。
- 遵守 `AGENTS.md`：只用 CPU；每次运行使用新的输出目录；不修改冻结协议；提交不添加 AI 署名。

## 尚未覆盖

TwoRoom 论文附录的长目标设置（目标 100 步、预算 150 步）暂缓；如果以后补做，所有模型都要在同一新协议下重跑。
