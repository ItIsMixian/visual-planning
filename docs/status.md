# 当前实验状态

研究结论只维护于团队研究文档（内部）。本页是执行入口，不按实验批次追加报告。

## 当前进度

- **物体位置辅助训练进行中**：116训练/77微调外评估episode，原损失两步rollout对照已核对，双环境CPU梯度预检通过、193场景特征缓存验收完成。GPU预算6小时；A100作业28227启动前被管理员取消，占用816秒；重投28246最后确认处于配置阶段。当前OOD HTTP431阻塞访问，恢复登录后先核对作业与用时，禁止重复投递。入口 `runs/cube-physical-supervision-001/state.json`，冻结方案为protocol-v2.json；未产生训练比较结论。

- **11月10日时间步状态读出完成**：193开发episode×62候选的5/10/15/20/25步E/P特征补录、10套分组读出及独立复算完成；入口 `runs/cube-state-readout-005/state.json`。终点特征与旧缓存最大差值0，第25步读出预测逐位复现003。全部时间步特征已本地保存，CPU-only、GPU0、封存集未动；主文档revision193已回读核验。HPC27869入口保留。

- **11月9日非线性能力与空间对照完成**：核读出、保留线性输入的加法读出、固定通道投影下2×2/16×16空间对照及测试预测重建核验完成；入口 `runs/cube-state-readout-004/state.json`，细网格特征已本地保存。模型读出训练全部本地CPU、GPU0、封存集未动；主文档revision192已回读核验。OOD恢复会话27445保留供查看。

- **11月9日读出对照与候选差异实验完成**：E/P分域拟合及去场景均值训练、配对统计和权重重建核验完成；入口 `runs/cube-state-readout-003/state.json`（002保留绝对位置对照）。全程本地CPU、无浏览器、GPU0、封存集未访问；主文档revision191已更新并回读。

- **11月9日 Cube 状态读出诊断已完成**：193开发场景按episode隔离五折，E训练读出器后配对测试E/P；证据与独立复算见 `runs/cube-state-readout-001/state.json`。CPU-only、GPU0，封存集未访问。代码提交d254dae；原主文档已同步至revision190并回读核验。按用户要求保留一个OOD/JupyterLab会话（27423，2小时有效期）。

- **限时探索已收尾**：351场景P缺项、评分机制对照与证据审计完成，尚无可靠可部署评分替代。原主文档已更新至revision187；后续状态与封存约束以 `runs/cube-score-intervention-003/state.json` 为准。GPU累计0小时，自动任务已暂停。旧002证据保留，未改共享原回放或PushT。

- **10月16日限时探索已收尾**：五阶段评分干预已下载并本地复算，351场景P扩展因云任务取消仅完成2场景预检，未报告全量成绩。无训练、GPU累计0小时；原主文档记录正负结果与预测排序保真度分析。证据、资源账本及截止暂停状态见 `runs/cube-score-intervention-001/state.json`，合并证据见同目录 `cube-score-exploration-evidence-001.zip`。

- **下一轮探索入口**：Cube v2 的真实未来E评分跨模型错误对照已完成，未训练或重新仿真。结论与边界在原版主文档“下一轮探索一”；机器证据为 `runs/cube-e-ranking-exploration-001`，复算入口为 `scripts/analyze_cube_e_ranking.py`。

- **Cube v2 已完成（10月14日）**：351留出与193开发均完成确定化回放、LeWM/JEPA-WMs P/T/E、新旧物理比较和本地独立复算。主文档revision159已更新共享入口。留出LeWM145/182/193、JEPA130/154/163；开发LeWM79/104/108、JEPA72/85/91。完整证据入口 `runs/cube-replay-v2-001/cube-v2-final-evidence-002.zip`；执行及核验记录见同目录state.json与final-status.json。

- **Cube v2 共享库**：HPC `runs/cube-v2-heldout-003`（351×62）与 `runs/cube-v2-development-002`（193×62）。协议冻结、预检逐位一致；旧库保留，PushT不变。下列旧结果仅供追溯，新的Cube模型接入统一使用v2。

- **已核验**：官方 LeWM 的 Cube351、TwoRoom300、PushT干净105及加噪210；C-JEPA PushT干净105及加噪210。PushT两组都只有21条独立示范，按示范聚类统计。
- **JEPA-WMs Cube**：自训vanilla、2个pass。旧回放上只能做P/E（T因旧回放缺完整状态而缺失）；改用Cube v2后三评分已补齐：留出351为P/T/E 130/154/163，四类130/147/41/33，E−P +9.40个百分点［5.70,13.11］，T−P +6.84［3.70,10.26］；开发193为72/85/91。
- **JEPA-WMs PushT**：加噪210已核验，P/T/E为156/166/173，四类156/24/25/5；E−P +8.10个百分点［2.86,13.33］，按21条示范聚类。干净105也已核验：P/T/E为90/96/92，四类90/5/7/3；按21示范聚类，E−P +1.90［−4.76,9.52］、T−P +5.71［0,12.38］。初版105起点级区间已作废，正确汇总为003，评分与点估计不变。最新作业编号、输出、失败和补片回执统一见 `runs/heldout-three-task-001/state.json`，提交前必须读远端回执，避免重复。
- 所有严格配对的结果和证据包已核验。旧诊断自动推进任务均已暂停，计算资源已释放，AutoDL 已关机。用户负责的诊断（LeWM 三任务、C-JEPA PushT、JEPA-WMs Cube/PushT）全部完成；队友的 DINO-WM、Delta-JEPA 尚未开始（共享数据计划经私有 Hugging Face 数据集仓库分发），入口见 [teammate_guide.md](teammate_guide.md)。TwoRoom 长目标与 C-JEPA 去速度项的实际规划验证暂缓。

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
