from pathlib import Path
import csv,json,hashlib,platform,subprocess
import numpy as np
p=Path(__file__).resolve().parent;b=p.parent
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run():
    cfg=read(p/'config.json');base=read(p/'baseline.json');coarse=read(b/'baseline.json');scenes=read(b/'scenes.json')
    raw=np.load(p/'fine-distances.npz');dist,start=raw['distance'],raw['start'];idx=np.arange(200)
    ref={(int(r['scene']),r['mode']):int(r['chosen']) for r in csv.DictReader((p/'baseline-scenes.csv').open())}
    layers=np.array([s['stratum'] for s in scenes])
    allout={};rows=[];records=[]
    for mode in 'PE':
        wins={'baseline':np.array([ref[i,mode] for i in idx])}
        for m in ('temporal','shuffled'):
            with np.load(p/(m+'-scores.npz')) as z:
                assert z[mode].shape==(200,62) and np.isfinite(z[mode]).all()
                wins[m]=z[mode].argmin(1)
        for layer in ('open','blocked','initial_success'):
            ids=idx[layers==layer];n=len(ids);vec={}
            rng=np.random.default_rng(3072);draw=rng.integers(0,n,(10000,n))
            for m,w in wins.items():
                v=dist[ids,w[ids]];diff=v-dist[ids].min(1);vec[m]=diff
                for i,reg in zip(ids,diff):records.append(dict(scene=i,mode=mode,layer=layer,method=m,winner=w[i],regret=reg,distance=dist[i,w[i]],start=start[i]))
                rows.append(dict(layer=layer,mode=mode,method=m,n=n,regret=float(diff.mean()),progress=int((v<start[ids]).sum()),mean_choice=int((w[ids]==60).sum())))
            assert abs(vec['baseline'].mean()-base[layer][mode]['regret'])<1e-10
            bounds={}
            for name,m1,m2 in [('difference','temporal','baseline'),('control','shuffled','temporal')]:
                diff=vec[m1]-vec[m2];bounds[name]=dict(mean=float(diff.mean()),ci=np.percentile(diff[draw].mean(1),[2.5,97.5]).tolist())
            limit=max(.05*vec['baseline'].mean(),.02)
            bounds['open_margin']=float(limit);bounds['noninferior']=bool(bounds['difference']['ci'][1]<=limit)
            bounds['improved']=bool(bounds['difference']['ci'][1]<0)
            bounds['beats_control']=bool(bounds['control']['ci'][0]>0)
            allout[layer+'-'+mode]=bounds
    for name,data in [('method-summary.csv',rows),('method-scenes.csv',records)]:
        with (p/name).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    held={}
    for m in ('temporal','shuffled'):
        v=[json.loads(l) for l in (p/(m+'-validation.jsonl')).read_text().splitlines()]
        assert [r['step'] for r in v]==list(range(5000,50001,5000));held[m]=v[-1]
    result=dict(outcomes=rows,paired=allout,heldout=held)
    (p/'results.json').write_text(json.dumps(result,indent=2))
    lines=['# PointMaze 时间距离：细网格复核','','## 修订前整格结果','',
           '原始结果与原报告保留。70 个被墙挡场景的全部 4,340 个终点留在各自起点格，两种打分的平均遗憾均为 0。开阔层预测 / 回放分别为 0 与 0.016 格。整格指标无法区分格内终点，这是本次修订的原因。','',
           '## 修订后空间检查','','新指标的任何结果产生前已冻结 config.json（提交 d0f2331）。原地图每格细分为 20×20，使用子格中心表示所在位置。8 邻接 Dijkstra 的水平、竖直和对角步长分别为 0.05、0.05 和 0.05√2 格。对角移动要求两侧正交邻居均可通行。该距离是离散近似，仅按墙格阻挡，不模拟小球半径。物理回放、分组和候选保持原样。','',
           '被墙挡层回放平均遗憾 0.183 格，高于 0.02 格停线。62 条候选最好与最差终点距离差的中位数为 0.390 格；70/70 场有至少一条比起点更近的候选。开阔层相应为 0.371 格、124/125 场。这里可以检验格内局部方向排序。','',
           '![三个被墙挡场景](endpoints.png)','','## 留出轨迹帧对指标','','|方法|帧对数|预测 ≤ 实际|MAE（环境步）|中位超出量（环境步）|','|---|---:|---:|---:|---:|']
    nm={'baseline':'原平方距离','temporal':'时间距离','shuffled':'乱序对照'}
    group={'open':'开阔','blocked':'被墙挡','initial_success':'开局成功（单列）'}
    mode_name={'P':'预测打分','E':'回放打分'}
    for m,r in held.items():lines.append(f"|{nm[m]}|{r['n']}|{r['at_most_actual']:.2%}|{r['mae']:.2f}|{r['median_excess']:.2f}|")
    lines+=['','## 两层方法比较','','平均遗憾越小越好。进展是所选终点的细网格路程比起点短。两种标准均以格为单位。','','|层|打分|方法|平均遗憾|进展场数|选择 60 号|','|---|---|---|---:|---:|---:|']
    for r in rows:
        lines.append(f"|{group[r['layer']]}|{mode_name[r['mode']]}|{nm[r['method']]}|{r['regret']:.4f}|{r['progress']}/{r['n']}|{r['mean_choice']}/{r['n']}（{r['mean_choice']/r['n']:.1%}）|")
    lines+=['','区间按层以场景为单位配对重采样 10,000 次，种子 3072。正的“乱序 − 时间”表示时间距离更好。','','|层|打分|时间 − 原（95% 区间）|乱序 − 时间（95% 区间）|','|---|---|---:|---:|']
    for key,stats in allout.items():
        if key.startswith('initial'):continue
        layer,mode=key.split('-')
        def fmt(o):return f"{o['mean']:+.4f} [{o['ci'][0]:+.4f}, {o['ci'][1]:+.4f}]"
        lines.append(f"|{group[layer]}|{mode_name[mode]}|{fmt(stats['difference'])}|{fmt(stats['control'])}|")
    yes=lambda b:'通过' if b else '未通过'
    lines+=['','## 结论','',f"第一关：开阔层回放{yes(allout['open-E']['noninferior'])}，预测{yes(allout['open-P']['noninferior'])}，两者非劣界均为 0.020 格。第二关：被墙挡层回放{yes(allout['blocked-E']['improved'])}。时间顺序对照（被墙挡层回放）{yes(allout['blocked-E']['beats_control'])}。",'','## 假设与边界','','短时动作可能提供朝向出口的局部线索。被墙挡层终点均未跨出起始粗格，现有结果不能证明完成绕墙、走过拐角或闭环导航。']
    (p/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(result))
if __name__=='__main__':run()
