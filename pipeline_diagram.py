from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(10,3.8));ax.set_xlim(0,10);ax.set_ylim(-.45,4);ax.axis('off')
def box(x,y,w,h,txt,face='#eef6f5',edge='#28717c'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05,rounding_size=.12',facecolor=face,edgecolor=edge,linewidth=1.4))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=10,color='#183344',linespacing=1.3)
def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#5b7580',lw=1.5))
box(.12,1.55,1.48,.93,'English clause\n(one sentence)')
box(2.06,2.60,2.15,.83,'Word/char TF-IDF\n+ SVM')
box(2.06,1.55,2.15,.83,'Frozen MiniLM\n+ classifier')
box(2.06,.50,2.15,.83,'LegalBERT-small\npartial fine-tuning')
for a in [(2.06,3.015),(2.06,1.965),(2.06,.915)]:arrow((1.60,2.015),a)
box(4.75,1.49,1.91,1.05,'Compare scores\nor combine\n(ensemble)')
for a in [(4.21,3.015),(4.21,1.965),(4.21,.915)]:arrow(a,(4.75,2.015))
box(7.20,1.49,2.50,1.05,'8 independent\nrisk decisions\n(score ≥ threshold)',face='#fff5e3',edge='#bb8c3c')
arrow((6.66,2.015),(7.2,2.015))
ax.text(5.0,-.16,'Fit on TRAIN  •  select thresholds on VALIDATION  •  evaluate on TEST',ha='center',fontsize=10,color='#40606b',fontweight='bold')
fig.tight_layout();fig.savefig(Path('results/pipeline.png'),dpi=180,bbox_inches='tight');plt.close(fig)
