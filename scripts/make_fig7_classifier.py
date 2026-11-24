from pathlib import Path
"""Fig. 7 - classifier multi-seed. No in-image title (caption carries it); the y-axis
is truncated at 80, which the caption states."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, csv
ps=list(csv.DictReader(open(str(Path(__file__).resolve().parents[1] / 'outputs' / 'classifier_multiseed_perseed_2026-09-10.csv'))))
sm=list(csv.DictReader(open(str(Path(__file__).resolve().parents[1] / 'outputs' / 'classifier_multiseed_summary.csv'))))
cols=['in_domain_balanced_acc','crossdomain_fixed_recall','crossdomain_rotary_recall']
seeds=[int(r['seed']) for r in ps]
vals=np.array([[float(r[c]) for c in cols] for r in ps])
means=[float(r['mean']) for r in sm]; stds=[float(r['std']) for r in sm]
plt.rcParams.update({'font.size':8})
fig,ax=plt.subplots(figsize=(3.9,2.35),dpi=600); x=np.arange(3)
ax.bar(x,means,yerr=stds,width=0.58,color=['#1f5c8f','#8c8c8c','#8c8c8c'],edgecolor='black',
       linewidth=0.9,capsize=4,error_kw={'elinewidth':1.0,'capthick':1.0},zorder=2)
for i,(s,mk) in enumerate(zip(seeds,['o','s','^'])):
    ax.scatter(x,vals[i],marker=mk,s=42,facecolor='white',edgecolor='black',linewidth=1.0,zorder=3,label=f'seed {s}')
for xi,(mu,sd) in enumerate(zip(means,stds)):
    ax.text(xi,mu+sd+0.55,f'{mu:.1f} ± {sd:.1f}',ha='center',va='bottom',fontweight='bold',fontsize=8.2)
ax.set_ylim(80,103.5); ax.set_xticks(x)
ax.set_xticklabels(['In-domain\nbalanced acc','Cross-domain\nfixed-wing','Cross-domain\nrotary-wing'],fontsize=8.2)
ax.set_ylabel('accuracy / recall (%)',fontsize=8.6)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.legend(loc='lower right',frameon=False,fontsize=7.6)
fig.savefig(str(Path(__file__).resolve().parents[1] / 'figures' / 'fig8_classifier_multiseed.png'),bbox_inches='tight',pad_inches=0.02)
print('wrote fig8_classifier_multiseed.png')
