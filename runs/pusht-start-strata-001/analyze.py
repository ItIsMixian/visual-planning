from pathlib import Path
import csv, hashlib, json, platform, subprocess, traceback, zipfile
import numpy as np

out = Path(__file__).resolve().parent
runs = out.parent
v1 = runs/'pusht-temporal-distance-001'
v3 = runs/'pusht-temporal-distance-v3-002'
paths = dict(bank=runs/'four-cell-diagnostics-001/evidence.zip', groups=v1/'development_original_episode_groups.json',
             euclidean=v1/'euclidean-scores.npz', qrl=v3/'qrl-scores.npz', time_shuffled=v3/'time_shuffled-scores.npz',
             prior=v3/'head-results.json', oracle=runs/'pusht-pusher-oracle-filter-001/scenes.csv',
             strata=runs/'pusht-start-pose-candidates-001/result.json', config=out/'config.json')
methods=('euclidean','qrl','time_shuffled')
modes=dict(P='预测打分',T='真实历史辅助打分',E='回放打分')
criteria=dict(official='官方',block='仅 T 块')

def read(key):
    return json.loads(paths[key].read_text(encoding='utf-8-sig'))

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def write_csv(filename, rows):
    with (out/filename).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def analyze():
    cfg=read('config')
    prior=read('prior')['methods']
    demos=np.array(read('groups')['original_ids'])
    assert demos.shape==(300,)
    idx=np.arange(300)
    winners={}
    for method in methods:
        with np.load(paths[method]) as z:
            for mode in modes:
                scores=z[mode]
                assert scores.shape==(300,62) and np.isfinite(scores).all()
                winners[method,mode]=scores.argmin(1)
    flags={key:np.zeros((300,62),bool) for key in criteria}
    with zipfile.ZipFile(paths['bank']) as z:
        scenes=sorted(json.loads(z.read('runs/pusht-lewm-protocol-001/protocol.json'))['scenes'],key=lambda s:s['scene'])
        assert [s['scene'] for s in scenes]==idx.tolist()
        seen=set()
        for name in z.namelist():
            if '/lewm-pusht-diagnostic-002/' not in name or '/scene-' not in name or not name.endswith('/result.json'):
                continue
            r=json.loads(z.read(name)); i=r['scene']
            assert i not in seen and scenes[i]['row']==r['row']
            seen.add(i)
            ends=[traj[-1] for traj in r['physical']]
            flags['official'][i]=[e['success'] for e in ends]
            flags['block'][i]=[e['block_position']<20 and e['block_angle']<np.pi/9 for e in ends]
            assert all(winners['euclidean',m][i]==r['selected'][m] for m in modes)
        assert len(seen)==300
    pos=np.array([s['initial']['block_position'] for s in scenes])<20
    ang=np.array([s['initial']['block_angle'] for s in scenes])<np.pi/9
    masks={'都达标':pos&ang,'只有位置超标':~pos&ang,'只有角度超标':pos&~ang,'都超标':~pos&~ang,
           'T 块已到位':pos&ang,'需要推块':~(pos&ang),'全部（复核）':np.ones(300,bool)}
    assert [int(m.sum()) for m in masks.values()]==cfg['stratum_sizes']+cfg['merged_sizes']+[300]
    assert sha(paths['bank'])==read('strata')['bank_sha256']
    filtered={key:np.full(300,-1,int) for key in winners if key[0]!='time_shuffled'}
    with paths['oracle'].open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            key=({'LeWM':'euclidean','v3':'qrl'}[row['method']],row['mode'])
            i=int(row['scene']); new=int(row['new'])
            assert filtered[key][i]==-1 and int(row['old'])==winners[key][i] and 0<=new<62
            assert flags['official'][i,new]==(row['new_ok']=='True')
            assert flags['block'][i,new]==(row['new_block_ok']=='True')
            filtered[key][i]=new
    assert all((arr>=0).all() for arr in filtered.values())
    table=[]; bias=[]
    for group,mask in masks.items():
        sel=idx[mask]; n=len(sel)
        ids,cluster=np.unique(demos[mask],return_inverse=True)
        ng=len(ids)
        draws=np.random.default_rng(cfg['bootstrap']['seed']).multinomial(ng,np.full(ng,1/ng),cfg['bootstrap']['draws'])
        denominator=draws@np.bincount(cluster)
        for mode,label in modes.items():
            freq=[int((winners[m,mode][sel]==60).sum()) for m in methods]
            bias.append(dict(group=group,n=n,mode=mode,**{f'{m}_count':v for m,v in zip(methods,freq)},
                             **{f'{m}_percent':100*v/n for m,v in zip(methods,freq)}))
            for criterion,flag in flags.items():
                hits=[flag[sel,winners[m,mode][sel]] for m in methods]
                base,test,shuf=hits
                rescued=int((test&~base).sum()); broken=int((base&~test).sum())
                diff=test.astype(int)-base
                ci=np.percentile(100*(draws@np.bincount(cluster,weights=diff,minlength=ng))/denominator,[2.5,97.5])
                if n==300:
                    assert [x.sum() for x in hits]==[prior[m][mode][criterion]['success'] for m in methods]
                    np.testing.assert_allclose(ci,prior['qrl'][mode][criterion]['ci_pp'])
                    assert rescued==prior['qrl'][mode][criterion]['rescued'] and broken==prior['qrl'][mode][criterion]['broken']
                table.append(dict(group=group,n=n,demonstrations=ng,mode=mode,criterion=criterion,
                                  bank=int(flag[sel].any(1).sum()),baseline=int(base.sum()),v3=int(test.sum()),shuffled=int(shuf.sum()),
                                  rescued=rescued,broken=broken,delta=rescued-broken,delta_pp=100*diff.mean(),
                                  low=ci[0],high=ci[1],oracle_base=int(flag[sel,filtered['euclidean',mode][sel]].sum()),
                                  oracle_v3=int(flag[sel,filtered['qrl',mode][sel]].sum())))
    write_csv('comparison.csv',table);write_csv('candidate60.csv',bias)
    membership=[dict(scene=i,source_demo=demos[i],group=next(k for k,v in masks.items() if v[i]),row=scenes[i]['row'],
                     start_position=scenes[i]['initial']['block_position'],start_angle=scenes[i]['initial']['block_angle']) for i in range(300)]
    write_csv('membership.csv',membership)
    text=['# PushT 开局分组对照','']
    for row in table:
        if row['group']=='需要推块' and row['mode']=='E':
            text.append(f"需要推块的 202 场，{criteria[row['criterion']]}标准：原平方距离 {row['baseline']}，v3 回放打分 {row['v3']}，净变化 {row['delta']:+} 场，95% 区间 [{row['low']:.2f}, {row['high']:.2f}] 个百分点。")
    text+=['','本表是对已探索候选库的事后分析。位置误差 <20、角度误差 <π/9 算达标，等于阈值算超标。全库两道门槛沿用 v3 原报告，两道均未通过。分组结果不参与门槛判定。','',
           '每组按源示范聚类，种子 3072，配对重采样 10,000 次。区间针对 v3 减原平方距离的成功率差，单位为百分点。救回和破坏也采用这两个方法逐场配对。库内上限为 62 条中至少一条达标的场数。最后一列依次为普通 LeWM / v3 的过滤后成功场数。','',
           '|开局|场数|源示范数|标准|打分|库内上限|原平方距离|v3 时间距离|v3 乱序|救回 / 破坏|净场数|95% 区间（百分点）|真实落点诊断上限，不是方法结果（原 / v3）|',
           '|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|']
    for r in table:
        text.append(f"|{r['group']}|{r['n']}|{r['demonstrations']}|{criteria[r['criterion']]}|{modes[r['mode']]}|{r['bank']}|{r['baseline']}|{r['v3']}|{r['shuffled']}|{r['rescued']} / {r['broken']}|{r['delta']:+}|[{r['low']:.2f}, {r['high']:.2f}]|{r['oracle_base']} / {r['oracle_v3']}|")
    text+=['','## 选中 60 号候选（CEM 最终均值方案）','','同一个打分方法先选择候选，再用两种标准判定成功，因此两种标准共用一张选择比例表。','',
           '|开局|场数|打分|原平方距离|v3 时间距离|v3 乱序|','|---|---:|---|---:|---:|---:|']
    for r in bias:
        values=[f"{r[m+'_count']}/{r['n']}（{r[m+'_percent']:.1f}%）" for m in methods]
        text.append('|'+ '|'.join([r['group'],str(r['n']),modes[r['mode']],*values])+'|')
    (out/'report.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    print([r for r in table if r['group']=='需要推块' and r['mode']=='E'])
    print([(r['group'],r['euclidean_count'],r['n']) for r in bias if r['mode']=='P'])
if __name__=='__main__':
    metadata=dict(device='CPU',python=platform.python_version(),numpy=np.__version__,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  dirty=bool(subprocess.check_output(['git','status','--porcelain'])),sha256={str(p.relative_to(runs)):sha(p) for p in [*paths.values(),Path(__file__)]})
    try:
        analyze();metadata['status']='success'
    except Exception:
        metadata.update(status='failed',error=traceback.format_exc());raise
    finally:
        with (out/'run.json').open('x',encoding='utf8') as f:json.dump(metadata,f,indent=2)
