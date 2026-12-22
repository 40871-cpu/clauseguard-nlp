import json, hashlib
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
root=Path('source_memnet')
dataset=root/'local_database/ToS_100/dataset.csv'
foldfile=root/'prebuilt_folds/tos_100_splits_10_kfold.json'
df=pd.read_csv(dataset); folds=json.loads(foldfile.read_text())
r=pd.read_csv('metrics_by_fold.csv'); pred=pd.read_csv('predictions.csv')
cats=['A','CH','CR','LTD','TER']; methods=sorted(r.method.unique()); assert len(methods)==5
assert len(r)==250 and len(pred)==len(df)*5*5
assert not pred.duplicated(['fold','category','method','row']).any()
assert set(pred.prediction.unique())<={0,1}
ys=df[cats].to_numpy(); g=df.document_ID.to_numpy()
p=np.zeros((len(df),len(methods),len(cats)),np.uint8); coverage=np.zeros_like(p)
fold_diagnostics=[]
for fold_no,(f,sp) in enumerate(sorted(folds.items())):
    outer=np.flatnonzero(np.isin(g,sp['train'])); te=np.flatnonzero(np.isin(g,sp['test']))
    for tr_i,va_i in GroupShuffleSplit(n_splits=100,test_size=.2,random_state=610+fold_no).split(outer,groups=g[outer]):
        tr,va=outer[tr_i],outer[va_i]
        if ys[va].sum(0).min()>=4 and ys[tr].sum(0).min()>=10:break
    assert set(g[tr]).isdisjoint(g[va]) and set(g[outer]).isdisjoint(g[te])
    d={'fold':f,'train_docs':len(set(g[tr])),'validation_docs':len(set(g[va])),'test_docs':len(set(g[te])),'train_rows':len(tr),'validation_rows':len(va),'test_rows':len(te),'test_rows_exact_text_seen_in_train':int(df.text.iloc[te].isin(set(df.text.iloc[tr])).sum())}
    fold_diagnostics.append(d)
    for mi,m in enumerate(methods):
        for ci,c in enumerate(cats):
            pp=pred[(pred.fold==f)&(pred.method==m)&(pred.category==c)].sort_values('row')
            assert np.array_equal(pp.row.values,te)
            assert np.array_equal(pp.label.values,ys[te,ci])
            assert abs(f1_score(pp.label,pp.prediction,zero_division=0)-r[(r.fold==f)&(r.method==m)&(r.category==c)].f1.item())<1e-10
            p[te,mi,ci]=pp.prediction;coverage[te,mi,ci]+=1
assert np.all(coverage==1)
np.savez_compressed('oof_predictions.npz',predictions=p,labels=ys.astype(np.uint8),methods=np.array(methods),categories=np.array(cats))
published={'SVM':[.350,.673,.538,.636,.636],'CNN':[.361,.654,.584,.627,.612],'LSTM':[.326,.639,.498,.589,.589],'MANN weak':[.503,.670,.596,.649,.664],'MANN strong':[.526,.665,.606,.659,.666]}
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
audit={'dataset_rows':len(df),'document_count':int(df.document_ID.nunique()),'supports':dict(zip(cats,ys.sum(0).astype(int).tolist())),'no_positive_five_categories':int((ys.sum(1)==0).sum()),'folds':fold_diagnostics,'all_250_metrics_recomputed':True,'all_rows_predicted_once_per_method_category':True,'method_means':r.groupby('method').f1.mean().to_dict(),'published_table7':published,'published_per_class_best':np.max(list(published.values()),axis=0).tolist(),'sha256':{str(x):sha(x) for x in [dataset,foldfile,'embed.py','benchmark.py','audit.py','metrics_by_fold.csv','summary.csv','oof_predictions.npz','minilm/tokenizer.json','minilm/onnx/model_quint8_avx2.onnx']}}
Path('audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
