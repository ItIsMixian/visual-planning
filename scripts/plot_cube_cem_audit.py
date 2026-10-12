"""Plot empirical bank coverage and episode-bootstrap CEM search trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def figures(s):
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':9,'axes.titlesize':11,
                         'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none',
                         'axes.spines.top':False,'axes.spines.right':False})
    g=s['groups']['without_expert']['25']
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.1),layout='constrained',sharex=True,sharey=True)
    for ax,title,counts in zip(axs,['旧候选库 · 每例15条','CEM审计库 · 每例62条'],
                               [[118,91,111],[g['coverage'],g['predicted_success'],g['realized_success']]]):
        for j,(n,c,h) in enumerate(zip(counts,['#707980','#D55E00','#0072B2'],['','..','//'])):
            ax.barh(2-j,n/193*100,color=c,hatch=h,height=.58,edgecolor='white')
            ax.text(n/193*100+2,2-j,f'{n:g}/193\n{n/193:.1%}',va='center',fontsize=8)
        ax.set_yticks([2,1,0],['库内存在成功动作','预测特征选对','真实未来特征选对'])
        ax.set(xlim=(0,100),xlabel='场景比例（%）',title=title)
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('同样193个场景：候选覆盖和选择错误要分开看',fontsize=12)
    fig.supxlabel('第25步终点≤4cm；均不含专家。新旧库的数量与来源同时变化，非单因素对照。',fontsize=8)
    yield 'bank_attribution',fig

    fig,axs=plt.subplots(1,2,figsize=(7.2,3.3),layout='constrained')
    rng=np.random.default_rng(20261013);idx=rng.integers(0,193,(10000,193));x=np.arange(1,31)
    for metric,ax,label,color,style,scale in [
        ('predicted_cost',axs[0],'预测特征代价','#D55E00','--',1),
        ('realized_cost',axs[0],'真实特征代价','#0072B2','-',1),
        ('candidate_success',axs[1],'抽样候选成功比例','#009E73','-',100)]:
        matrix=np.array([[r[metric] for r in t['scenes']] for t in s['iteration_diagnostics']])*scale
        mean=matrix.mean(1)
        ci=np.array([np.quantile(v[idx].mean(1),[.025,.975]) for v in matrix])
        ax.plot(x,mean,label=label,color=color,linestyle=style,linewidth=1.8)
        ax.fill_between(x,ci[:,0],ci[:,1],color=color,alpha=.15)
    axs[0].set(title='分数下降是否反映真实改善？',ylabel='与目标的特征平方L2距离',ylim=(0,None))
    axs[0].legend(loc='upper right',frameon=False,fontsize=8)
    axs[1].set(title='实际成功比例确实在提高',ylabel='抽样候选成功比例（%）',ylim=(0,100))
    for ax in axs:
        ax.set(xlabel='CEM搜索轮次',xlim=(1,30),xticks=[1,5,10,15,20,25,30]);ax.grid(alpha=.15)
    fig.suptitle('每轮等概率抽2条候选，实际执行后再评分',fontsize=12)
    fig.supxlabel('同193个episode；阴影：episode bootstrap逐点95%区间，10,000次。不是全部9000条的覆盖率。',fontsize=8)
    yield 'search_progression',fig


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--summary',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--qa-tools',type=Path,required=True);p.add_argument('--export',action='store_true')
    a=p.parse_args();sys.path.insert(0,str(a.qa_tools))
    from visual_qa import audit_layout,render_preview
    from export_figure import export_figure
    s=json.loads(a.summary.read_text());assert s['complete'];a.output.mkdir(exist_ok=True)
    reports={}
    for name,fig in figures(s):
        render_preview(fig,str(a.output/(name+'_preview.png')),dpi=160)
        issues=audit_layout(fig);reports[name]=issues;print(name,issues)
        assert not any(level=='FAIL' for level,_ in issues)
        if a.export:
            export_figure(fig,str(a.output/name),formats=['svg','pdf','png'],dpi=300,
                          size_inches=tuple(fig.get_size_inches()),grayscale_preview=True,tight=False)
            # The external grayscale helper rewrites its source PNG with a tight crop.
            # Restore the requested final dimensions for the deliverable PNG.
            fig.savefig(a.output/(name+'.png'),dpi=300,bbox_inches=None)
        plt.close(fig)
    (a.output/'qa.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
    (a.output/'provenance.json').write_text(json.dumps(dict(
        summary_sha256=hashlib.sha256(a.summary.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        bootstrap_seed=20261013,bootstrap_samples=10000,scope='Internal diagnostic report; empirical counts and pointwise episode confidence bands'),indent=2))
