# 当前实验状态

研究结论集中维护于[原版飞书主文档](https://my.feishu.cn/docx/F6Hbdy6X3orr0Ax5tBpc55EDnJb)。本页只保留执行入口。

- **本轮 LeWM–Cube A/B/C 已完成**：标准基准、全新 episode 对照和姿态评分关联分析均已验收。
- **S1／S2**：36/50 与 35/50；起点未成功组 20/34 与 19/34。证据：`runs/cube-swm-standard-evidence-001`。
- **新 episode**：500 条采集完成，筛选后 136 场景 × 62 候选。P/T/E 成功数为 46/55/54，候选覆盖 58；四类数量为 46/78/10/2。
- **限制**：新旧行为分布明显不同，不能把比例变化仅归因训练隔离。193 例仍标为“未保证训练隔离的开发集”。整帧评分与机械臂姿态的关联不构成因果证明。
- **证据与复算**：`runs/cube-fresh-confirmation-evidence-001`；`runs/lewm-overnight-001/final-independent-qa.json`；执行状态 `runs/lewm-overnight-001/state.json`。12,576 文件哈希及 42,160 个候选时点特征代价已独立核验。
- **下一步尚未启动**：先核实原数据采集版本与策略，再决定新旧数据对照的解释；跨任务/跨模型按团队分工推进。不自动训练新模型。

## 执行入口

- [HPC 环境搭建](hpc_setup.md)
- [SWM 标准评测协议](swm_standard_alignment.md)
- [Cube DINO-WM 权重审计](cube_dino_checkpoint_audit.md)

旧试跑、分阶段诊断与排查材料在 [archive/](archive/)，仅供追溯；原始数据、权重、日志和运行证据保留在原位置。
