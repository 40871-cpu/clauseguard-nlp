from pathlib import Path
import numpy as np, json, joblib, re
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize
from scipy.sparse import hstack,csr_matrix
import pyarrow.parquet as pq
p=Path('results');res=json.loads((p/'metrics.json').read_text())
b=joblib.load(p/'classifier.joblib')
s='test'
def load(s):
    t=pq.read_table(f'data/{s}.parquet')
    texts=t['text'].to_pylist();y=np.zeros((len(texts),8),int)
    for i,z in enumerate(t['labels'].to_pylist()):y[i,z]=1
    return texts,y
t,y=load(s);v,yv=load('validation');tr,_=load('train')
def x_for(texts,s):
    word=b['word'].transform(texts)
    wc=normalize(hstack([word,b['char'].transform(texts)],format='csr'))
    if 'MiniLM' in b['winner']:return np.load(p/'embeddings.npz')[s]
    if 'Hybrid' in b['winner']:return normalize(hstack([wc,csr_matrix(np.load(p/'embeddings.npz')[s])],format='csr'))
    return wc if 'Word+char' in b['winner'] else word
def measure(y,p):
    a=np.c_[y,y.sum(1)==0];z=np.c_[p,p.sum(1)==0]
    return {'micro':float(f1_score(a,z,average='micro',zero_division=0)), 'macro':float(f1_score(a,z,average='macro',zero_division=0)), 'risk_macro':float(f1_score(y,p,average='macro',zero_division=0))}
def scores(texts,s):
    x=x_for(texts,s);clf=b['model']
    return clf.predict_proba(x) if 'LR' in b['winner'] else clf.decision_function(x)
ab={}
for xx, yy, split in [(t,y,'test'),(v,yv,'validation')]:
    m=scores(xx,split);default=.5 if 'LR' in b['winner'] else 0
    ab[split]={'untuned':measure(yy,(m>=default).astype(int)), 'tuned':measure(yy,(m>=b['thresholds']).astype(int))}
pred=(scores(t,'test')>=b['thresholds']).astype(int)
rng=np.random.default_rng(42);bs=[]
for _ in range(400):
    ii=rng.integers(0,len(y),len(y));bs.append(measure(y[ii],pred[ii])['macro'])
canon=lambda x:re.sub(r'\s+',' ',x.strip().lower())
trn=set(map(canon,tr)); val=set(map(canon,v)); tt=set(map(canon,t))
lengths=np.array([len(z.split()) for z in t]);cut=np.median(lengths)
detail={'threshold_ablation':ab,'bootstrap_sentence_macro_f1_CI95':np.quantile(bs,[.025,.975]).tolist(),'overlap_exact_normalized':{'train_validation_unique':len(trn&val),'train_test_unique':len(trn&tt),'validation_test_unique':len(val&tt),'test_rows_also_train':sum(canon(z) in trn for z in t)},'length_cut_median_words':float(cut),'short_test':{'rows':int((lengths<=cut).sum()),**measure(y[lengths<=cut],pred[lengths<=cut])},'long_test':{'rows':int((lengths>cut).sum()),**measure(y[lengths>cut],pred[lengths>cut])}}
(p/'analysis.json').write_text(json.dumps(detail,indent=2));print(json.dumps(detail,indent=2))
