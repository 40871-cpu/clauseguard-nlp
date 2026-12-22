from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import f1_score,precision_score,recall_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
p=ROOT/"results"
res=json.loads((p/"metrics.json").read_text())
analysis=json.loads((p/"analysis.json").read_text())
final=res.copy();final["models"]=[dict(v) for v in res["models"]]
legalpath=p/"legal_metrics.json"
if legalpath.exists():
    legal=json.loads(legalpath.read_text());final["legal"]=legal
    final["models"].append({k:legal[k] for k in ["model","validation","test","thresholds"]})
    ensemble_path=p/"ensemble_metrics.json"
    if ensemble_path.exists():
        ens=json.loads(ensemble_path.read_text());final["ensemble"]=ens
        final["models"].append({k:ens[k] for k in ["model","validation","test","thresholds"]})
    final["winner_selected_on_validation"]=max(final["models"],key=lambda r:r["validation"]["macro_f1"])["model"]
    if final["winner_selected_on_validation"] in (legal["model"],"Calibrated score ensemble"):
        table=pq.read_table(ROOT/"data/test.parquet")
        texts=table["text"].to_pylist();y=np.zeros((len(texts),8),int)
        for i,z in enumerate(table["labels"].to_pylist()):y[i,z]=1
        vtable=pq.read_table(ROOT/"data/validation.parquet");yv=np.zeros((vtable.num_rows,8),int)
        for i,z in enumerate(vtable["labels"].to_pylist()):yv[i,z]=1
        is_ensemble=final["winner_selected_on_validation"]=="Calibrated score ensemble"
        scores=np.load(p/("ensemble_predictions.npz" if is_ensemble else "legal_predictions.npz"));sw=np.array((ens if is_ensemble else legal)["thresholds"]);default=0 if is_ensemble else .5
        pred=(scores["test"]>=sw).astype(int)
        final["per_class"]=[{"name":n,"support":int(y[:,i].sum()),"precision":float(precision_score(y[:,i],pred[:,i],zero_division=0)),"recall":float(recall_score(y[:,i],pred[:,i],zero_division=0)),"f1":float(f1_score(y[:,i],pred[:,i],zero_division=0))} for i,n in enumerate(res["label_names"])]
        def measure(y,p):
            a=np.c_[y,y.sum(1)==0];b=np.c_[p,p.sum(1)==0]
            return {"micro":float(f1_score(a,b,average="micro",zero_division=0)),"macro":float(f1_score(a,b,average="macro",zero_division=0)),"risk_macro":float(f1_score(y,p,average="macro",zero_division=0))}
        final["examples"]=[]
        for i in range(len(y)):
            if (y[i]!=pred[i]).any() and len(final["examples"])<10:final["examples"].append({"row":i,"text":texts[i],"true":[res["label_names"][j] for j in np.flatnonzero(y[i])],"pred":[res["label_names"][j] for j in np.flatnonzero(pred[i])]})
        for i in [i for i in range(len(y)) if y[i].any() and (y[i]==pred[i]).all()][:5]:final["examples"].append({"row":i,"text":texts[i],"true":[res["label_names"][j] for j in np.flatnonzero(y[i])],"pred":[res["label_names"][j] for j in np.flatnonzero(pred[i])]})
        analysis["threshold_ablation"]={s:{"untuned":measure(yy,(scores[s]>=default).astype(int)),"tuned":measure(yy,(scores[s]>=sw).astype(int))} for s,yy in [("test",y),("validation",yv)]}
        rng=np.random.default_rng(42);bs=[]
        for _ in range(400):
            idx=rng.integers(0,len(y),len(y));bs.append(measure(y[idx],pred[idx])["macro"])
        analysis["bootstrap_sentence_macro_f1_CI95"]=np.quantile(bs,[.025,.975]).tolist()
        lengths=np.array([len(z.split()) for z in texts]);cut=np.median(lengths)
        analysis["short_test"]={"rows":int((lengths<=cut).sum()),**measure(y[lengths<=cut],pred[lengths<=cut])}
        analysis["long_test"]={"rows":int((lengths>cut).sum()),**measure(y[lengths>cut],pred[lengths>cut])}
    hist=legal["history"];fig,ax=plt.subplots(figsize=(6.8,3.3))
    ax.plot([r["epoch"] for r in hist],[r["validation"]["macro_f1"]*100 for r in hist],"o-",color="#16717c")
    ax.set_xlabel("Epoch");ax.set_ylabel("Validation macro-F1 (%)");ax.set_xticks([r["epoch"] for r in hist]);ax.grid(alpha=.25);fig.tight_layout();fig.savefig(p/"legal_learning.png",dpi=180);plt.close(fig)
final["analysis"]=analysis
(p/"final_metrics.json").write_text(json.dumps(final,indent=2,ensure_ascii=False))
names=[r["model"] for r in final["models"]]
labels=[n.replace(" tuned","").replace(" partial fine-tune","\npartial FT") for n in names]
fig,ax=plt.subplots(figsize=(10,4.7));xx=np.arange(len(names))
ax.bar(xx-.18,[r["test"]["micro_f1"]*100 for r in final["models"]],.36,label="Micro-F1",color="#2f7283")
ax.bar(xx+.18,[r["test"]["macro_f1"]*100 for r in final["models"]],.36,label="Macro-F1",color="#e4a455")
ax.axhline(83,ls="--",color="#64748b",label="Published Legal-BERT macro-F1")
ax.set_xticks(xx,labels,rotation=14,ha="right");ax.set_ylabel("F1 (%)");ax.set_ylim(0,105);ax.legend(loc="lower right",fontsize=8);ax.grid(axis="y",alpha=.2);fig.tight_layout();fig.savefig(p/"comparison.png",dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8.5,4.2));ax.barh(np.arange(8),[d["f1"]*100 for d in final["per_class"]],color="#2f7283")
ax.set_yticks(np.arange(8),[d["name"] for d in final["per_class"]]);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel("F1 (%)");ax.grid(axis="x",alpha=.2);fig.tight_layout();fig.savefig(p/"per_class.png",dpi=180);plt.close(fig)
print("final selected",final["winner_selected_on_validation"])
