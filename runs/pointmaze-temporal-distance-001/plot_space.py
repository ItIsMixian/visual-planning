from pathlib import Path
from collections import deque
import json,numpy as np,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager,colors
from matplotlib.patches import Rectangle
p=Path(__file__).resolve().parent
rows=json.loads((p/'scenes.json').read_text());s=next(x for x in rows if x['stratum']=='blocked')
maze=np.array(json.loads((p/'native_map.json').read_text()))
h,w=maze.shape
def rc_to_xy(rc):return np.array([rc[1]+.5-w/2,h/2-rc[0]-.5])
start=tuple(s['start_cell']);goal=tuple(s['goal_cell'])
q=deque([start]);parent={start:None}
while goal not in parent:
    r,c=q.popleft()
    for dest in [(r-1,c),(r+1,c),(r,c-1),(r,c+1)]:
        if maze[dest]==0 and dest not in parent:parent[dest]=(r,c);q.append(dest)
path=[];cell=goal
while cell is not None:path.append(rc_to_xy(cell));cell=parent[cell]
path=np.array(path[::-1]);assert len(path)-1==s['bfs']
with np.load(p/'replays'/f"{s['scene']:03d}.npz") as f:xy=f['xy'];assert (f['bfs']==s['bfs']).all()
a,b=rc_to_xy(start),rc_to_xy(goal)
plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['axes.unicode_minus']=False
fig,(ax,bx)=plt.subplots(1,2,figsize=(9.4,4.5),layout='constrained')
ax.imshow(maze,extent=(-w/2,w/2,-h/2,h/2),cmap=colors.ListedColormap(['#f7f8f7','#475461']),vmin=0,vmax=1,interpolation='nearest')
ax.plot(path[:,0],path[:,1],color='#129075',lw=2,label='地图最短路')
ax.plot(*np.stack([a,b]).T,ls=':',color='#da8035',lw=2,label='直线')
ax.scatter(*a,color='#253951',marker='*',s=100,zorder=5);ax.scatter(*b,color='#c56930',s=65,marker='X',zorder=5)
ax.set_title(f"场景 {s['scene']}：直线 {s['straight']:.0f} 格，绕墙 {s['bfs']} 格");ax.legend(loc='lower left',fontsize=9)
bx.add_patch(Rectangle((-.5,-.5),1,1,fc='#f7f8f7',ec='#475461',lw=2))
rel=xy-a;bx.scatter(rel[:,0],rel[:,1],s=20,c='#307eaa',alpha=.63,label='候选终点');bx.scatter(0,0,marker='*',s=95,c='#162e43',label='起点')
bx.set(xlim=(-.59,.59),ylim=(-.59,.59),aspect='equal',title='放大起点格：62 个回放终点',xlabel='相对起点的横向位移（格）',ylabel='纵向位移（格）')
bx.legend(loc='upper left',fontsize=9);ax.set_xticks([]);ax.set_yticks([])
fig.savefig(p/'blocked-example.png',dpi=160)
