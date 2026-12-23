# 答辩演练

## 约 90 秒英文讲述

If a planner fails, would seeing the future have helped? We first checked whether any proposed action could reach the goal. On Cube-double, only six of twenty natural pools contained a successful action. Our planner found three. That leaves fourteen failures that even a perfect reranker cannot fix.

We then added constructed actions so every pool contained a success. Showing the scorer the real endpoint changed nineteen choices. It repaired one failure and broke one success. The average rank improved, yet the planner still succeeded only three times.

We also tested the reliability of this diagnosis. We replayed the same physical state, changed only the current image, and rescored both inputs on the same CPU path. Half the winners changed even though rank correlation averaged point nine six. One repair and one loss again canceled.

On PushT, correcting the latest history slot while keeping top-one execution fixed improved LeWM from eighty-three to ninety-four successes. The separate forty-scene check moved in the same direction, but only five outcomes changed. Our recommendation is to measure coverage, inspect paired reversals, and follow the selected actions through replanning before attributing failure to prediction.

## 追问

- **能否说真实未来没用？** 不能。只替换固定候选的终点表征。最佳成功名次从 218.65 提到 139.15，仍有大量失败动作排在前面。全程轨迹、重新采样和其他任务都不在这个对照里。
- **为什么用增强池？** 自然池只有六次真正可选。加 20 条构造序列后每池都有成功动作。池间难度变化，不能相减当成评分器效应。并列按原序取第一，真实全局评分随机破并列的期望是 3.67。
- **像素到底哪里不同？** 物理状态一致，边界误差集中，同一后端重复一致。无法锁定某个驱动。21.66% 是通道，40.41% 是位置。归档与 CPU 路径本身已有四处选择差异，所以只比较同精度两臂。A 损失、C 修复、B 只在中途碰到目标。
- **为什么 255 不是独立样本数？** 85 个演示各有三个种子。先在演示内平均再重采样。DINO 修复 32、损失 10，LeWM 修复 53、损失 30。净值相近不代表不确定性相同。
- **两种历史纠正相同吗？** 62 条候选的三槽重置对假干预，与 300 条候选的末槽纠正对自由预测，处理和分母都不同。二者都依赖特权信息。
- **区间为正为何仍谨慎？** 重采样从观测到的五胜零负和 35 个平局抽取，无法抽到未观察到的损失。零假设下五个不一致对同向的双侧概率为 2/32，三模型 Holm 后为 0.1875。前 20 已含在 40 内。
- **现场演示** 运行 python repro/summary_check.py，先解释配对表，再展示 100 与 40 的独立结果。脚本使用汇总计数，不能据此声称重跑模型。私有回执权限和三例图片授权分开。
