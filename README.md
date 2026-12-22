# Visual Planning Research

研究视觉世界模型为何选错动作：区分候选不足（没得挑）、预测误差（想错了）与表征／评分问题（看错了）。

## Ctrl + See · NYU Computer Vision
[Report reproduction guide](docs/ctrlsee/README.md) · [Source map](docs/ctrlsee/SOURCE-MAP.md) · [Analysis code](src/visual_planning/ctrlsee) · [CPU tests](tests/test_ctrlsee.py)

To run the public checks without the private experiment archives, install the report dependencies and run the tests from this checkout.

~~~sh
python -m pip install -r docs/ctrlsee/requirements.txt
python -m pip install -e .
python -m unittest discover -s tests -p "test_ctrlsee.py"
~~~

The complete score audit requires the approved team archive. The original search and rendering studies need their own logs. The public tests use synthetic inputs. Documents dated earlier in the semester describe the experiments as they stood at that time.

## Site settings for historical jobs

Only cluster jobs need these variables. Set VP_SLURM_ACCOUNT to your authorized allocation, VP_PYTORCH_LAUNCHER to the site's PyTorch launcher path and VP_EXPECTED_USER to the intended job owner for the C-JEPA evaluation. The original job owner check remains mandatory. No credentials are required for the CPU tests.

The DINOv2 interpolation helper in scripts/cjepa_legacy_position.py is extracted from Transformers v4.40.2 with its source notice intact. See [Apache License 2.0](third_party/transformers/LICENSE).

## 从这里开始

**CV 课程报告** · 见 [Ctrl + See 复算指南](docs/ctrlsee/README.md)。单条命令从归档分数生成 12 张结果表和两张图，另有从原始记录重建输入的说明。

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

## 研究记录

- [执行状态与下一步](docs/status.md)
- [HPC 搭建指南](docs/hpc_setup.md)
- [队友工作说明](docs/teammate_guide.md)
- [SWM 标准评测协议](docs/swm_standard_alignment.md)

历史诊断报告集中在 [docs/archive/](docs/archive/)，不作为当前结论入口。数据、权重和运行证据仍在 Git 之外保存。
