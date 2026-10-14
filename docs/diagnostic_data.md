# 诊断数据下载与配对约定

已发布到私有组织数据集：[ctrl-see-lab/visual-planning-diagnostics](https://huggingface.co/datasets/ctrl-see-lab/visual-planning-diagnostics)。

- 固定版本：`51c1deffebda015a735011e9f76a74c8641ac927`
- 发布目录：`2026-10-14-v1`
- 总量：20,064,235,435 字节（约20.06 GB），106个发布文件，其中89个数据分片。
- 7套固定场景库，共1,733个场景、107,446条候选。不是原始完整训练集或模型权重。
- 上传后已核对远端大小与LFS SHA256，小文件已重新下载核验；迁移到组织后版本与文件未改变。
- 机器可读的固定版本与逐文件SHA256见[provenance/diagnostic_dataset.json](../provenance/diagnostic_dataset.json)。

## 获取访问权限

加入项目组织 **Ctrl+See👀 (`ctrl-see-lab`)**，只下载数据使用组织`read`角色即可。组织成员邀请入口为[Members](https://huggingface.co/organizations/ctrl-see-lab/settings/members)。目前数据集还保留人工访问审批（gated manual），组织成员如遇访问申请页，需申请并由管理员批准。GitHub代码访问权不等于私有HF数据访问权。每人使用自己的HF账户和token，不共享管理员token。

## 下载与校验

```bash
python -m pip install huggingface_hub
hf auth login
python scripts/download_diagnostic_dataset.py \
  --repo ctrl-see-lab/visual-planning-diagnostics \
  --revision 51c1deffebda015a735011e9f76a74c8641ac927 \
  --cohorts cube_heldout_v2 pusht_noisy_val tworoom_heldout \
  --output data/diagnostics
```

按任务下载需要的cohort。脚本核验目录清单、分片SHA256和每个解包文件的SHA256；拒绝不安全路径、重复成员和内容不同的已有文件。失败后可用相同命令继续，已有正确文件不会被重新覆盖。保留同一固定revision，不用移动的`main`做复现实验。

| cohort | 场景数 | 分片数 | 分片大小（十进制） |
|---|---:|---:|---:|
| `cube_development_v2` | 193 | 10 | 6.176 GB |
| `cube_heldout_v2` | 351 | 18 | 11.134 GB |
| `pusht_development` | 300 | 15 | 0.697 GB |
| `pusht_clean_val` | 105 | 6 | 0.224 GB |
| `pusht_noisy_val` | 210 | 11 | 0.437 GB |
| `tworoom_development` | 274 | 14 | 0.658 GB |
| `tworoom_heldout` | 300 | 15 | 0.721 GB |

## 解包布局

```text
COHORT/
  protocol.json
  manifest.json
  selection.json          # Cube另有此文件
  scenes/GLOBAL_SCENE_ID/
    source_window.npz
    source.json
    actions.npy
    ...
```

`source_window.npz`是原始HDF中起点到目标的26帧**示范窗口**：索引0为规划初始观察，25为目标。原字段名和值保留；数值dtype不变，HDF可变长文本无损转成固定宽度NumPy文本，原dtype记录于`source.json`，不依赖pickle。`source.json`同时记录原HDF行号、全局场景ID及episode/cluster信息。原HDF行号是来源，不是此26帧窗口的下标。

**Cube v2：** `replay/candidate-NNN.npz`保留完整25步无损图像、qpos/qvel/ctrl/qacc/qacc_warmstart及其他已保存仿真状态、本体量、距离和标签；`replay/result.json`含候选文件哈希。`candidate_config.json`保留候选生成及归一化配置。两个集合都排除附加专家，只使用原跨轮62条候选。

**PushT / TwoRoom：** `replay_pixels.npz`是62条候选在5、10、15、20、25步的5个已保存图像时点；`features.npz`包含完整25步物理状态，以及原LeWM特征和成本；`result.json`包含25步物理测量和标签。不要把图像的5时点误当成状态只保存5步，也不要宣称存在未保存的中间图像。

本发布是**全部原有有效回放记录的完整版**，不是五时点Cube精简版。失败尝试、重复硬链接、旧Cube回放、作废136、最终轮300候选、权重、缓存和凭据均不包括。

## 接入新模型

- 配对键为cohort、全局scene ID、candidate index。`actions.npy`顺序固定，不重新采样候选，不把原开发capture局部编号当全局编号。
- 原始动作单位、归一化统计、目标偏移25步、评分时点和成功标准保持协议约定。不能用示范窗口图像替代候选真实回放。
- 新模型需自行编码回放图像，不能把LeWM特征当作其他模型特征。需要真实本体历史时读已保存状态/本体量。
- Cube必须统一v2；不混用旧评分或标签。原始HDF全量训练数据仍可用于复现训练/模型加载，但做这轮诊断不得自行重新抽场景。
- 两个PushT val cohort都只有21条独立示范，使用原始示范ID聚类bootstrap；105/210不是独立样本数。开发集不保证训练隔离，加噪val使用反推噪声方案。
- 这是可移植发布布局。旧研究脚本中的HPC绝对路径与全量HDF读取需适配为这些窗口和回放文件，不能直接把这个目录当作旧`runs/`根目录。冻结协议原文中的绝对路径仅是历史来源。

数据集迁移只更改所有者和入口，文件内容与固定版本保持不变。上游数据和代码的原有许可仍适用。
