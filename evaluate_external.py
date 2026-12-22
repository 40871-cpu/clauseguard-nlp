import csv,json,numpy as np
from pathlib import Path
from sklearn.metrics import f1_score,precision_score,recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
import pyarrow.parquet as pq,joblib
from predict import ClauseScanner,FinalScanner
ROOT=Path(__file__).resolve().parent
p=ROOT/'results'; rows=[r for r in csv.DictReader((ROOT/'external/github_pilot_annotations.csv').open()) if r['review_status']!='excluded']
texts=[r['sentence'] for r in rows]
y=np.zeros((len(rows),8),int)
for i,r in enumerate(rows):
    for k in r['labels'].split(';'):
        if k:y[i,int(k)]=1
labels=json.loads((p/'metrics.json').read_text())['label_names'];supported=np.flatnonzero(y.sum(0)>0)
def measure(pred):
    return {'micro_f1_risk':float(f1_score(y,pred,average='micro',zero_division=0)),'macro_f1_supported_risks':float(f1_score(y[:,supported],pred[:,supported],average='macro',zero_division=0)),'exact_match':float((y==pred).all(1).mean()),'number_flagged':int(pred.any(1).sum())}
b=joblib.load(p/'classifier.joblib');official=json.loads((p/'metrics.json').read_text())
base=next(z for z in official['models'] if z['model']=='Word TF-IDF + SVM')
table=pq.read_table(ROOT/'data/train.parquet');traintext=table['text'].to_pylist();yt=np.zeros((len(traintext),8),int)
for i,z in enumerate(table['labels'].to_pylist()):yt[i,z]=1

clf=OneVsRestClassifier(LinearSVC(**base['params'])).fit(b['word'].transform(traintext),yt)
bp=(clf.decision_function(b['word'].transform(texts))>=0).astype(int)
scan=ClauseScanner();hp=np.zeros_like(y)
for i,names in enumerate(scan.predict(texts)):
    for name in names:hp[i,labels.index(name)]=1
out={'rows':len(rows),'risk_rows':int(y.any(1).sum()),'label_support':y.sum(0).tolist(),'supported_risk_labels':[labels[k] for k in supported],'models':{base['model']:measure(bp),scan.name:measure(hp)},'note':'Single AI-assisted, non-expert pilot annotation; not used for training or model selection.'}
if (p/'legal_metrics.json').exists():
    import torch
    from transformers import AutoTokenizer
    from finetune_legal import LegalClassifier
    tok=AutoTokenizer.from_pretrained('legal_model',local_files_only=True)
    model=LegalClassifier();saved=torch.load(p/'legal_delta.pt',weights_only=True);model.load_state_dict(saved['delta'],strict=False);model.eval()
    with torch.no_grad():sp=model(**tok(texts,truncation=True,max_length=128,padding=True,return_tensors='pt')).sigmoid().numpy()
    out['models']['LegalBERT-small partial fine-tune']=measure((sp>=np.array(saved['thresholds'])).astype(int))
if (p/'ensemble_metrics.json').exists():
    em=json.loads((p/'ensemble_metrics.json').read_text())
    
    from predict import FinalScanner as _FinalScanner
    fs=_FinalScanner()
    if fs.name.startswith('Calibrated'):
        ep=np.zeros_like(y)
        for i,names in enumerate(fs.predict(texts)):
            for name in names:ep[i,labels.index(name)]=1
        out['models'][fs.name]=measure(ep)
(p/'external_metrics.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
