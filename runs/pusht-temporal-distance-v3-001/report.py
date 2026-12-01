import json
from pathlib import Path
p=Path(__file__).resolve().parent
data=json.loads((p/'head-results.json').read_text())
lines=['# PushT 时间距离 v3','', '每组固定训练 50,000 步，候选库只在训练结束后评测。区间单位为百分点。','','|方法|打分|成功标准|成功/300|救回|破坏|净变化|95% 区间|','|---|---|---|---:|---:|---:|---:|---|']
for method,title in [('euclidean','原平方距离'),('v2_qrl','v2'),('qrl','v3'),('time_shuffled','v3 乱序')]:
    for mode,label in zip('PTE',['预测打分','真实历史辅助打分','回放打分']):
        for criterion,name in [('official','官方'),('block','仅 T 块')]:
            r=data['methods'][method][mode][criterion]
            lines.append(f"|{title}|{label}|{name}|{r['success']}|{r['rescued']}|{r['broken']}|{r['delta']:+}|[{r['ci_pp'][0]:.2f}, {r['ci_pp'][1]:.2f}]|")
lines+=['','## 留出专家帧对','']
for m,name in [('qrl','v3'),('time_shuffled','乱序对照')]:
    v=data['expert_validation'][m]
    lines.append(f"{name}（{v['n']} 对）预测不超过实际步数的比例 {v['at_most_actual']:.2%}，MAE {v['mae']:.3f} 步，中位超出量 {v['median_excess']:.3f} 步。")
lines+=['', '第一关'+('通过' if data['gate1'] else '未通过')+'，第二关'+('通过' if data['gate2'] else '未通过')+'。']
with (p/'report.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
