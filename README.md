# Visual Planning Research

利用交互数据改善视觉表征对动作后果预测与规划的支持。当前阶段是 PushT 基线复现与诊断，尚未确定新的模型方法。

## 目录约定

- `src/visual_planning/`：可测试、与单次实验无关的工具。
- `configs/`：完整实验协议；新实验增加配置，不复制脚本。
- `scripts/`：薄入口；数据准备、评估与报告各司其职。
- `tests/`：索引、协议与回放正确性检查。
- `provenance/`：旧代码来源与官方版本清单。
- `docs/`：研究决策与当前状态。

数据、权重、环境、官方仓库和运行产物不进 Git。HPC 工作根目录记作 `$VP_ROOT`（例如 `/scratch/<NetID>/visual_planning_2026fa`），其中 `repos/` 保存官方代码，`data/` 保存数据，`runs/` 保存每次运行。此研究仓库部署在该根目录下的 `research/`。从零搭建 HPC 环境见 [docs/hpc_setup.md](docs/hpc_setup.md)。

## 第一条流程

需要 Python 3.10+。CPU 回放依赖固定在 `requirements-replay.txt`；PyTorch/torchvision 使用 CPU 发行版安装，之后保存实际完整依赖锁定文件。

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-replay.txt
python -m pip install -e . --no-deps
python scripts/audit_pusht_replay.py --data $VP_ROOT/data/lewm/pusht_expert_train.h5 --output $VP_ROOT/runs/replay-audit-001
```

输出目录必须不存在，防止覆盖旧证据。每次运行保存输入哈希标识、参数、环境版本、代码 Git 状态、结果或失败信息。一次运行只支持它实际检查过的结论。

## 比较原则

先验证官方/历史基线，再接入候选方法。模型预测距离、真实终态的 latent 距离与真实任务指标分别记录。同一比较必须共享状态、目标、候选动作和时间跨度。历史 PushT 的七维状态缺少方块速度；统一置零是受控补全，不代表精确恢复原轨迹。不能以排序失败直接认定 encoder 丢失信息。

Office Hour 总结：https://my.feishu.cn/docx/S8mQdpp9fo1Q9exrmUncDgnZn4d

## 验证入口与证据

- 当前状态：[docs/status.md](docs/status.md)
- 完整 CPU 基线结果（45/50）：[docs/baseline_cpu_result.md](docs/baseline_cpu_result.md)
- 权重来源与兼容适配：[provenance/legacy_checkpoint.md](provenance/legacy_checkpoint.md)
- 真实数据预处理与 rollout：[docs/real_data_validation.md](docs/real_data_validation.md)
- 原生 CEM/模拟器闭环及观测警告诊断：[docs/closed_loop_validation.md](docs/closed_loop_validation.md)

`scripts/smoke_legacy_checkpoint.py` 共享权重加载入口：默认检查前向，`--data` 检查真实数据，`--closed-loop` 检查原生闭环。完整 CPU 评估另传 `--closed-loop-config configs/baseline_full_cpu.json`。权重、历史源码路径和新输出目录均须显式指定；完整依赖版本随每次运行保存，不能把当前环境称为原始训练环境。
