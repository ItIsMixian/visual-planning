"""Verify and report the preregistered stop from saved features and physical endpoints."""
from pathlib import Path
import csv,hashlib,json,platform,subprocess
import numpy as np
p=Path(__file__).resolve().parent
def read(n):return json.loads((p/n).read_text(encoding='utf-8-sig'))
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
scenes=read('scenes.json');result=read('baseline.json')
with (p/'baseline-scenes.csv').open() as f:rows={(int(r['scene']),r['mode']):r for r in csv.DictReader(f)}
assert len(rows)==400 and len(scenes)==200
inputs={}
for s in scenes:
    i=s['scene'];ap=p/'actions'/f'{i:03d}.npz';ep=p/'replays'/f'{i:03d}.npy';rp=ep.with_suffix('.npz')
    with np.load(ap) as a,np.load(rp) as r:
        g=a['goal'];b=r['bfs']
        assert (a['actions'][-1]==0).all() and a['actions'].shape==(62,25,2)
        for k,fs in [('P',a['P']),('E',np.load(ep))]:
            w=int(np.sum((fs.astype(float)-g)**2,-1).argmin());row=rows[i,k]
            assert w==int(row['chosen']) and int(b[w]-b.min())==int(row['regret']) and int(b[w]<s['bfs'])==int(row['progress'])
    for file in [ap,rp,ep]:inputs[str(file.relative_to(p))]=sha(file)
for name in ['scenes.json','native_map.json','head-settings.json','native_config.json','space_gate.json','images.npz','autodl-cpu-verification.json','numerical-parity.json','baseline-scenes.csv','baseline.json','endpoint-cell-audit.json']:
    if (p/name).is_file():inputs[name]=sha(p/name)
assert result['stop'] and result['blocked']['E']['regret']==0
header=['# td-maze 第 0–1 阶段结果','','## 空间检查','','被墙挡层回放平均遗憾为 0.000 格，触发预先冻结的 ≤0.10 格停线。70 场、4,340 个候选，全部终点仍在各自起点格。没有一场能用终点 BFS 格数把候选区分开。','',
'## 候选库分层结果','','|分层|打分|场数|平均遗憾（格）|比起点近|选最终均值 60 号|','|---|---|---:|---:|---:|---:|']
for layer,label in [('blocked','被墙挡'),('open','开阔'),('initial_success','开局成功（单列）')]:
    for mode,method in [('P','预测打分'),('E','回放打分')]:
        r=result[layer][mode];n=r['n']
        header.append(f"|{label}|{method}|{n}|{r['regret']:.3f}|{r['progress']}/{n}|{r['mean_choice']}/{n}（{r['mean_choice']/n:.1%}）|")
header+=['','## 留出轨迹帧对指标','','按停线未训练时间距离头与乱序头。at_most_actual、MAE、中位超出量均无测量值。两道方法比较门槛未检验。','','## 判读','','本次 25 步、零初速度、格子中心出发的候选在被墙挡层没有跨格终点。格内移动在当前 BFS 指标下等价。本轮可以判断该固定库缺乏比较空间，尚不能判断时间距离能否学会绕墙。','','## 执行记录','','HPC 上使用经源端数值对照的第 6 轮权重。搜索和评估使用相同渲染后端的起点、目标和回放终点。跨渲染器预检存在非零像素差，因此使用同后端结果作为正式结果。GPU 作业 51702 的计算进程用时 226.12 秒，Slurm 单卡分配 248 秒（0.069 A100 小时）。']
(p/'td-maze-report.md').write_text('\n'.join(header)+'\n',encoding='utf8')
(p/'final-run.json').write_text(json.dumps(dict(status='completed_stop_at_space_check',git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dirty=bool(subprocess.check_output(['git','status','--porcelain'])),versions=dict(python=platform.python_version(),numpy=np.__version__),verified_choices=len(rows),hdf5_input_sha=read('data-transfer-verified.json')['source_sha256'],model_sha=read('autodl-cpu-verification.json')['epoch6_object_sha256'],files=inputs),indent=2))
print(json.dumps(result))

