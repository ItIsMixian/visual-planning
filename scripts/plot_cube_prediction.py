"""Plot measured candidate costs and matched-context teacher-forcing diagnostic."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(__doc__)
p.add_argument('candidates',type=Path);p.add_argument('teacher_force',type=Path)
a=p.parse_args()
m=json.loads((a.candidates/'measurements.json').read_text())
tf=json.loads((a.teacher_force/'measurements.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(11.6,3.7),sharey=True,layout='constrained')
for ax,i in zip(axes,[7,16,17]):
    rows=[x for x in m if x['scene']==i and x['candidate']=='learned']
    t=[x for x in tf if x['scene']==i and x['candidate']=='learned']
    for data,key,label,color,style in [
        (rows,'predicted_goal_cost','Predicted rollout','#2166ac','-o'),
        (rows,'actual_goal_cost','Actual observation','#b2182b','-s'),
        (t,'teacher_forced_goal_cost','Actual history + prediction','#238b45','--^')]:
        ax.plot([x['step'] for x in data],[x[key] for x in data],style,label=label,color=color,lw=2)
    ax.set_title(f'Scene {i} | final distance {rows[-1]["actual_distance_m"]*100:.1f} cm')
    ax.set_xlabel('Executed raw-action steps');ax.set_xticks([5,10,15,20,25]);ax.set_ylim(0,415)
    ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Goal distance in latent space\n(squared L2; lower is better)')
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
for ext in ['png','svg']:fig.savefig(a.candidates/f'prediction_vs_actual.{ext}',dpi=180)
