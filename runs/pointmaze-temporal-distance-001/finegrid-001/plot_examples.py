from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,colors,font_manager
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
p=Path(__file__).resolve().parent;b=p.parent
scenes=json.loads((b/'scenes.json').read_text())
grid=np.array(json.loads((b/'native_map.json').read_text()));h,w=grid.shape
records={(int(r['scene']),r['mode']):r for r in csv.DictReader((p/'baseline-scenes.csv').open())}
fields=np.load(p/'example-fields.npz');ids=[int(k) for k in fields.files]
cost=np.load(p/'fine-distances.npz');start=cost['start'];dist=cost['distance']
font='Microsoft YaHei'
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'pdf.fonttype':42})
scale=max(abs(dist[ids]-start[ids,None]).ravel());norm=colors.TwoSlopeNorm(vmin=-scale,vcenter=0,vmax=scale)
fig,axes=plt.subplots(2,3,figsize=(13,8.3),gridspec_kw={'height_ratios':[1,1.55]})
for col,i in enumerate(ids):
    s=scenes[i];a=np.array(s['start_xy']);g=np.array(s['goal_xy']);r,c=s['start_cell']
    field=fields[str(i)];pos=np.array([r*20+10,c*20+10]);path=[pos.copy()]
    while field[tuple(pos)]>1e-9:
        cand=[]
        for dr,dc in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]:
            nxt=pos+[dr,dc]
            if dr and dc and (not np.isfinite(field[pos[0]+dr,pos[1]]) or not np.isfinite(field[pos[0],pos[1]+dc])):continue
            if np.isclose(field[tuple(nxt)]+np.hypot(dr,dc)/20,field[tuple(pos)],rtol=0,atol=1e-8):cand.append(nxt)
        assert cand;pos=cand[0];path.append(pos.copy())
    path=np.array(path);route=np.c_[(path[:,1]+.5)/20-w/2,h/2-(path[:,0]+.5)/20]
    ax=axes[0,col];ax.imshow(grid,extent=(-w/2,w/2,-h/2,h/2),cmap=colors.ListedColormap(['#fafaf8','#59646d']),interpolation='nearest')
    ax.plot(*route.T,color='#6861a3',lw=1.6);ax.scatter(*a,c='k',marker='+',s=55);ax.scatter(*g,c='#bd551e',marker='X',s=48)
    ax.add_patch(Rectangle(a-.5,1,1,fill=False,ec='#3099bb',lw=1.5));ax.set(xticks=[],yticks=[],title=f'场景 {i}  ·  起点格与目标')
    z=axes[1,col]
    for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)]:
        if grid[r+dr,c+dc]==1:z.add_patch(Rectangle((dc-.5,-dr-.5),1,1,facecolor='#59646d',edgecolor='none'))
    z.add_patch(Rectangle((-.5,-.5),1,1,fill=False,ec='#84929e',lw=1))
    z.plot(*(route-a).T,color='#6861a3',lw=1.6,ls='--',zorder=2)
    xy=np.load(b/'replays'/f'{i:03d}.npz')['xy']-a
    sc=z.scatter(*xy.T,c=dist[i]-start[i],norm=norm,cmap='BrBG_r',s=32,edgecolors='#444',linewidths=.35,zorder=3)
    z.scatter(0,0,c='black',marker='+',s=100,zorder=5)
    idx=[int(records[i,'P']['chosen']),int(records[i,'E']['chosen']),int(dist[i].argmin())]
    for k,m,size in zip(idx,['s','D','*'],[165,95,240]):
        z.scatter(*xy[k],facecolors='none',edgecolors='black',marker=m,s=size,lw=1.3,zorder=6)
    z.set(xlim=(-.61,.61),ylim=(-.61,.61),aspect='equal',xlabel='横向位移（格）',title=f'预测 #{idx[0]}　回放 #{idx[1]}　最佳 #{idx[2]}')
    if col==0:z.set_ylabel('纵向位移（格）')
fig.subplots_adjust(top=.89,bottom=.22,left=.06,right=.97,wspace=.20,hspace=.25)
fig.suptitle('同一批 25 步候选，在起点格内朝哪个方向走？',fontsize=17)
handles=[Line2D([],[],color='#6861a3',ls='--',label='一条细网格最短路'),Line2D([],[],ls='',marker='+',color='black',label='起点'),Line2D([],[],ls='',marker='X',color='#bd551e',label='目标')]
for mark,name in [('s','预测打分'),('D','回放打分'),('*','最佳终点')]:handles.append(Line2D([],[],ls='',marker=mark,markerfacecolor='none',markeredgecolor='k',markersize=9,label=name))
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.113),ncol=6,frameon=False)
cax=fig.add_axes([.29,.085,.42,.019]);cb=fig.colorbar(sc,cax=cax,orientation='horizontal');cb.set_label('终点剩余路程 − 起点剩余路程（格）　负值表示更近')
fig.savefig(p/'endpoints.png',dpi=170);fig.savefig(p/'endpoints.pdf');plt.close(fig)
