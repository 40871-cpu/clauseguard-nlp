import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
r=pd.read_csv('scores.csv')
s=r.groupby(['category','method']).f1.mean()*100
f=r.groupby(['fold','method']).f1.mean().unstack()*100
fig,axes=plt.subplots(1,2,figsize=(9,2.65),layout='constrained',gridspec_kw={'width_ratios':[1,1.18]})
a,b=axes
for ax in axes:
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y',color='#d9e1e7',lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5,labelsize=9)
for m,col,marker in [('word','#70819a','s'),('fusion','#e47935','^'),('guided','#006960','o')]:
    a.scatter(s.index.levels[0],s.unstack()[m],color=col,label=m.capitalize(),marker=marker,s=38)
a.set_title('Mean positive F1 (%)',loc='left',fontsize=11)
a.legend(ncol=3,fontsize=8,frameon=False,loc='lower center',bbox_to_anchor=(.5,-.34),handletextpad=.15,columnspacing=.7)
diff=f.guided-f.fusion
b.bar(range(10),diff,color=['#006960' if x>0 else '#c55c34' for x in diff])
b.axhline(0,color='#263a54',lw=.9)
b.set_xticks(range(10));b.set_xlabel('Outer fold',fontsize=9)
b.set_title('Guided minus Fusion (percentage points)',loc='left',fontsize=11)
fig.savefig('comparison.pdf')
