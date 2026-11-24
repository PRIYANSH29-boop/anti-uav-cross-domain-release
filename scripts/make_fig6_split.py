from pathlib import Path
"""Fig. 6 - original split vs source-disjoint re-split. Numbers: in-domain 0.966 (original,
primary protocol) / 0.584 (source-disjoint, primary protocol); DUT 0.521 (original split,
three-seed mean, multi-seed convention) / 0.478 (source-disjoint, primary protocol).
The convention difference is stated in the caption. No in-image title."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
orig=[0.966,0.521]; disj=[0.584,0.478]
plt.rcParams.update({'font.size':8})
fig,ax=plt.subplots(figsize=(3.9,2.3),dpi=600)
x=np.arange(2); w=0.36
b1=ax.bar(x-w/2,orig,w,label='original split',color='#1f77b4',edgecolor='black',linewidth=0.8,zorder=2)
b2=ax.bar(x+w/2,disj,w,label='source-disjoint re-split',color='#2ca17d',edgecolor='black',linewidth=0.8,zorder=2)
for bars in (b1,b2):
    for r in bars:
        ax.text(r.get_x()+r.get_width()/2, r.get_height()+0.022, f'{r.get_height():.3f}',
                ha='center', va='bottom', fontsize=8.2, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(['In-domain','DUT zero-shot'],fontsize=8.4)
ax.set_ylabel('mAP@0.5',fontsize=8.6); ax.set_ylim(0,1.15)
ax.set_yticks([0,0.2,0.4,0.6,0.8,1.0])
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.legend(frameon=False,fontsize=7.8,loc='upper right')
fig.savefig(str(Path(__file__).resolve().parents[1] / 'figures' / 'fig3_split_strategy.png'),bbox_inches='tight',pad_inches=0.02)
print('wrote fig3_split_strategy.png')
