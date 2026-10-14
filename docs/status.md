# 当前实验状态

研究结论只维护于[原版飞书主文档](https://my.feishu.cn/docx/F6Hbdy6X3orr0Ax5tBpc55EDnJb)。本页是执行入口，不按实验批次追加报告。

## 当前进度

- **Cube v2 已完成（10月14日）**：351留出与193开发均完成确定化回放、LeWM/JEPA-WMs P/T/E、新旧物理比较和本地独立复算。主文档revision159已更新共享入口。留出LeWM145/182/193、JEPA130/154/163；开发LeWM79/104/108、JEPA72/85/91。完整证据入口 `runs/cube-replay-v2-001/cube-v2-final-evidence-001.zip`；执行及核验记录见同目录state.json与final-status.json。

- **Cube v2 共享库**：HPC `runs/cube-v2-heldout-003`（351×62）与 `runs/cube-v2-development-002`（193×62）。协议冻结、预检逐位一致；旧库保留，PushT不变。下列旧结果仅供追溯，新的Cube模型接入统一使用v2。

- **已核验**：官方 LeWM 的 Cube351、TwoRoom300、PushT干净105及加噪210；C-JEPA PushT干净105及加噪210。PushT两组都只有21条独立示范，按示范聚类统计。
- **JEPA-WMs Cube**：自训vanilla、2个pass，351场景P/E已完成并核验：P130、E163，四类130/147/41/33，反向8；E−P +9.40个百分点［5.70,13.11］。T缺失，不标成完整三评分。结果与边界已写入主文档（revision149）。
- **JEPA-WMs PushT**：加噪210已核验，P/T/E为156/166/173，四类156/24/25/5；E−P +8.10个百分点［2.86,13.33］，按21条示范聚类。干净105也已核验：P/T/E为90/96/92，四类90/5/7/3；按21示范聚类，E−P +1.90［−4.76,9.52］、T−P +5.71［0,12.38］。初版105起点级区间已作废，正确汇总为003，评分与点估计不变。最新作业编号、输出、失败和补片回执统一见 `runs/heldout-three-task-001/state.json`，提交前必须读远端回执，避免重复。
- All strictly paired results and evidence archive 002 are verified; Cube T remains unavailable because the original full state was not saved. The deadline (2026-10-13 07:00 New York / 11:00 UTC) has passed. Automation `automation-2` is **PAUSED**. Compute resources are released and AutoDL is off. No new experiments were started after the deadline; old cube/lewm-7 automations remain paused.

## 不可忽略的边界

- `proprio_tokens=0`不表示不用本体状态：当前JEPA-WMs使用16维feature拼接，Cube原始本体输入19维。P只需起点，T需真实历史，E只用原图像。
- Cube旧候选回放没有完整逐步qpos/qvel，也没有初始ctrl/qacc/qacc_warmstart。两候选控制恢复这3项后，重复回放逐步状态、本体量、像素均逐位一致，支持缺失内部状态是补录差异来源。**不放宽容差，不用新回放替代旧T。**证据：`runs/jepawms-resume-001/input-audit-conclusion.json`与同目录`evidence/`。
- SWM第一步用数据集观察覆盖reset观察。当前P遵循此原生接口；起点夹爪接触等量与重置后传感量不完全一致是协议限制，不因看到结果再换输入。P/E差距不能全部归因于纯predictor误差。
- Cube193、原PushT/TwoRoom场景是未保证训练隔离的开发集。Cube旧136新episode分布不匹配，仅保留历史证据。当前Cube/TwoRoom正式库通过冻结分布和重叠验收；PushT21条val与185条训练示范来源分离，但checkpoint完整训练清单仍缺。
- PushT噪声来自训练残差反推，非作者原采集代码；210例原始状态/动作/像素重复性通过。旧训练起点重加噪和H264修复已永久停止，失败证据保留。
- CPU-only，不训练、不申请GPU；排除top-down和temporal PointMaze。权重已通过私有HF转到本地/HPC并校验，AutoDL已关机。不同模型输入、表征、汇聚及训练进度不同；固定LeWM候选诊断不能直接当总体模型性能或encoder因果对比。

## 执行入口

- [HPC环境搭建](hpc_setup.md)、[SWM标准评测协议](swm_standard_alignment.md)、[Cube DINO-WM权重审计](cube_dino_checkpoint_audit.md)
- [LeWM诊断](../scripts/diagnose_lewm_planar.py)、[C-JEPA共享库诊断](../scripts/diagnose_cjepa_shared_bank.py)、[JEPA-WMs共享库诊断](../scripts/diagnose_jepawms_bank.py)
- [原诊断独立复算](../scripts/summarize_planar_diagnostics.py)、[JEPA-WMs复算](../scripts/summarize_jepawms_diagnostics.py)、[Cube姿态关联](../scripts/analyze_cube_pose_scoring.py)
- [C-JEPA评分分解](../scripts/analyze_cjepa_proprio_score.py)、[LeWM评分对照](../scripts/analyze_lewm_score_control.py)

历史报告在[archive/](archive/)，仅供追溯；原始数据、权重、日志和失败证据不移动、不覆盖。机器配置、哈希与运行结果保存在`runs/`，不进入Git。
