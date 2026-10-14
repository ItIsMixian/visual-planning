# Visual Planning Research

研究视觉世界模型为何选错动作：区分候选不足（没得挑）、预测误差（想错了）与表征／评分问题（看错了）。

**当前状态（2026-10-14）**：官方 LeWM 在 Cube、PushT、TwoRoom 上，C-JEPA 在 PushT 上，自训 JEPA-WMs 在 Cube、PushT 上，开发集和留出集的诊断都已完成。下一步由队友把 DINO-WM 和 Delta-JEPA 接入同一套诊断。详细结论见[研究主文档（飞书）](https://my.feishu.cn/docx/F6Hbdy6X3orr0Ax5tBpc55EDnJb)。

## 从这里开始

1. 读 [AGENTS.md](AGENTS.md)：运行规则。
2. 按 [docs/hpc_setup.md](docs/hpc_setup.md) 在 HPC 上搭好环境，并找到共享场景库。
3. 队友按 [docs/teammate_guide.md](docs/teammate_guide.md) 先复现 LeWM 结果，再接入自己的模型。
4. 各实验的 HPC 输出位置和当前限制见 [docs/status.md](docs/status.md)。

## 目录约定

- `src/visual_planning/`：可测试、与单次实验无关的工具。
- `configs/`：完整实验协议；新实验增加配置，不复制脚本。
- `scripts/`：薄入口；数据准备、评估与报告各司其职。
- `tests/`：索引、协议与回放正确性检查。
- `provenance/`：旧代码来源与官方版本清单。
- `docs/`：研究决策与当前状态。

数据、权重、环境、官方仓库和运行产物不进 Git。HPC 工作根目录记作 `$VP_ROOT`（例如 `/scratch/<NetID>/visual_planning_2026fa`），其中 `repos/` 保存官方代码，`data/` 保存数据，`runs/` 保存每次运行。此研究仓库部署在该根目录下的 `research/`。从零搭建 HPC 环境见 [docs/hpc_setup.md](docs/hpc_setup.md)。

## 运行约定

需要 Python 3.10+，依赖按 `requirements-cube-cpu.lock.txt` 安装（详见 hpc_setup）。输出目录必须不存在，防止覆盖旧证据。每次运行保存输入哈希标识、参数、环境版本、代码 Git 状态、结果或失败信息。一次运行只支持它实际检查过的结论。

## 比较原则

先验证官方/历史基线，再接入候选方法。模型预测距离、真实终态的 latent 距离与真实任务指标分别记录。同一比较必须共享状态、目标、候选动作和时间跨度。历史 PushT 的七维状态缺少方块速度；统一置零是受控补全，不代表精确恢复原轨迹。不能以排序失败直接认定 encoder 丢失信息。

Office Hour 总结：https://my.feishu.cn/docx/S8mQdpp9fo1Q9exrmUncDgnZn4d

## 当前入口

- [执行状态与下一步](docs/status.md)
- [HPC 搭建指南](docs/hpc_setup.md)
- [队友工作说明](docs/teammate_guide.md)
- [SWM 标准评测协议](docs/swm_standard_alignment.md)
- [研究主文档（飞书）](https://my.feishu.cn/docx/F6Hbdy6X3orr0Ax5tBpc55EDnJb)

历史诊断报告集中在 [docs/archive/](docs/archive/)，不作为当前结论入口。数据、权重和运行证据仍在 Git 之外保存。
