# Cube DINO-WM 对照：权重与协议审计

2026-10-10。原计划第6步已启动审计，但跨模型评测尚未执行。

## 已取得的候选基线

LeWM官方README列出Cube `dinowm_noprop`，但Drive入口通过网页检索和Edge均返回404；官方HF作者账户列出的4个模型为LeWM。不能因此断言所有DINO Cube权重都不可得。

在[官方仓库issue 104](https://github.com/lucas-maes/le-wm/issues/104)找到后续论文作者发布的复现：[fafraob/point-cloud-ogb-cube](https://huggingface.co/fafraob/point-cloud-ogb-cube)。其中 `dino-wm/` 是RGB模型，不能因仓库名含point-cloud而误认为它输入点云。

- 来源：Point-LeWM论文作者训练的DINO-WM无本体感知版本；不是LeWM作者的原版checkpoint。
- HF版本：`ebf42b0905f83634a5bfa5f721fca7b8c70f355a`。
- 权重：`dino-wm/checkpoints/model_latest.pth`，88,838,431字节，已下载；SHA256 `f1c103a876becd0041bbecc41503260fc9ab4d34ec8877f30d5014cf3e63e325`与HF LFS元数据一致。
- 复现代码版本：`d2ba2f7e3a1cacdddb3b2991dcc7bd463b733a48`；其记录的原DINO-WM版本为`0a9492fa12044b852ae9e001cc74604b79c8bb0c`。

## 已核实的配置

冻结DINOv2 ViT-S/14，patch特征；predictor深度6、16个heads；历史3帧；每个动作块5原始步，5维原始动作标准化后拼为25维。No-proprio实现使用全零占位输入，经proprio编码器形成常量，不能把环境真实状态喂给它。

模型配置img_size=224，但官方VWorldModel内部将DINO编码输入resize到196，形成196个patch。图像先缩放到[0,1]并按mean/std=0.5归一化，不能直接复用LeWM的ImageNet预处理。动作归一化参数来自该checkpoint随附`swm_h5_norm_stats.json`，也不能未经核对直接复用当前LeWM参数。

官方视觉评分对最后预测patch特征与目标patch特征取均方误差。需要共享物理候选、分别使用各模型原生特征与预处理，不比较两种模型的原始代价值大小。

## 加载检查与剩余验证

1. 已在CPU通过受限反序列化（weights_only=True及显式允许的已审阅模型类），1/2/3帧历史前向均输出有限值，动作和proprio编码维度检查通过。证据：`runs/cube-dino-checkpoint-audit-001/predictor_check.json`。这只验证predictor张量接口，不等于完整DINO视觉系统验收。checkpoint仅包含三个模型模块，没有epoch字段；发布的hydra.yaml没有完整训练预算或实际训练episode名单，因此确切训练轮数和划分仍未知。训练脚本默认split并非checkpoint实际划分的证据。
2. 需要核对RGB与当前数据的对应关系、动作归一化与块顺序；将自己的缓存rollout适配器与官方VWorldModel逐时点对齐验证，先CPU，再根据实测吞吐登记GPU评测预算。
3. 本轮固定候选由LeWM引导的CEM生成。共享它们可做条件于此候选分布的诊断，不能代表两个完整原生规划系统的优劣，也不能把差异只归因于encoder。
4. 如训练episode隔离仍未知，只能报告数据内诊断；第三方复现需明确标注来源，不能用于声称复现官方论文数字。

审计材料和来源哈希：`runs/cube-dino-checkpoint-audit-001/`。除权重外，包含模型卡、配置、归一化、训练数据适配代码、规划代码、原始世界模型源码、HF元数据和静态pickle检查结果。
