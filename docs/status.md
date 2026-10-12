# 当前实验状态

研究结论集中维护于[原版飞书主文档](https://my.feishu.cn/docx/F6Hbdy6X3orr0Ax5tBpc55EDnJb)。本页只保留执行入口。

- **本轮已完成**：官方 LeWM 的 Cube、PushT、TwoRoom，以及官方 C-JEPA PushT（mask=1）。全程 CPU、冻结权重；Cube 复用已验收的标准基准、193 例开发诊断及 136 例新 episode 对照。
- **结果与证据入口**：`runs/four-cell-diagnostics-001/results.json`、`final-independent-qa.json`、`evidence.zip`；执行状态为同目录的 `state.json`。这些生成文件不进入 Git。
- **HPC 正式库**：`runs/lewm-pusht-diagnostic-002`、`runs/lewm-tworooms-diagnostic-001`、`runs/cjepa-pusht-diagnostic-001`。PushT 的两个模型使用完全相同的 300×62 动作与真实回放。
- **PushT 修复记录**：方块角度必须先于位置恢复。旧 `lewm-pusht-diagnostic-001` 只保留排查证据；正式结果用修正后的002。动作及 P 特征保持一致，全部成功标签未变化。
- **后续范围**：自训 JEPA-WMs 与队友负责的模型尚未在本轮完成；实际 P 规划器的评分改进及闭环收益也未验证。无效的 top-down、temporal PointMaze 继续排除。

## 执行入口

- [HPC 环境搭建](hpc_setup.md)
- [SWM 标准评测协议](swm_standard_alignment.md)
- [Cube DINO-WM 权重审计](cube_dino_checkpoint_audit.md)
- [LeWM 两任务诊断](../scripts/diagnose_lewm_planar.py)、[C-JEPA 共享库诊断](../scripts/diagnose_cjepa_shared_bank.py)
- [独立结果复算](../scripts/summarize_planar_diagnostics.py)、[C-JEPA 评分分解](../scripts/analyze_cjepa_proprio_score.py)、[LeWM 评分对照](../scripts/analyze_lewm_score_control.py)

旧试跑、分阶段诊断与排查材料在 [archive/](archive/)，仅供追溯；原始数据、权重、日志和运行证据保留在原位置。
