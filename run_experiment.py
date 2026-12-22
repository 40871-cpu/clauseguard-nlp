from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import json,time,hashlib,sys
import numpy as np
from scipy.sparse import hstack,csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score,precision_score,recall_score,precision_recall_curve
from sklearn.preprocessing import MultiLabelBinarizer,normalize
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import ParameterGrid
import joblib,pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
OUT=Path('results');OUT.mkdir(exist_ok=True)
NAMES=['Limitation of liability','Unilateral termination','Unilateral change','Content removal','Contract by using','Choice of law','Jurisdiction','Arbitration']
splits=['train','validation','test']
texts={};labels={}
for s in splits:
    t=pq.read_table(f'data/{s}.parquet')
    texts[s]=t['text'].to_pylist()
    labels[s]=MultiLabelBinarizer(classes=list(range(8))).fit_transform(t['labels'].to_pylist())
def add_none(y):return np.c_[y,(y.sum(axis=1)==0).astype(int)]
def metrics(y,p):
    yt,yp=add_none(y),add_none(p)
    return {'micro_f1':float(f1_score(yt,yp,average='micro',zero_division=0)), 'macro_f1':float(f1_score(yt,yp,average='macro',zero_division=0)), 'risk_macro_f1':float(f1_score(y,p,average='macro',zero_division=0)), 'risk_micro_f1':float(f1_score(y,p,average='micro',zero_division=0)), 'exact_match':float((y==p).all(axis=1).mean())}
def threshold_tune(y,scores):
    thresholds=[]
    for i in range(8):
        precision,recall,candidates=precision_recall_curve(y[:,i],scores[:,i])
        vals=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
        best=np.flatnonzero(np.isclose(vals, max(vals)))
        thresholds.append(float(candidates[best[len(best)//2]]))
    return np.array(thresholds)
def stats():
    return {s:{'rows':len(texts[s]),'risk':int(labels[s].any(1).sum()),'label_support':labels[s].sum(0).tolist(),'median_words':float(np.median([len(t.split()) for t in texts[s]])), 'sha256':hashlib.sha256(Path(f'data/{s}.parquet').read_bytes()).hexdigest()} for s in splits}
def make_v(analyzer,ngram,min_df=2):
    return TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,min_df=min_df,sublinear_tf=True,max_features=120000,dtype=np.float64)
word=make_v('word',(1,2))
char=make_v('char_wb',(3,5))
features={}
for v, key in [(word,'word'),(char,'char')]:
    print('Vectorizing',key,flush=True)
    v.fit(texts['train'])
    features[key]={s:v.transform(texts[s]) for s in splits}
features['wordchar']={s:normalize(hstack([features['word'][s],features['char'][s]],format='csr'),copy=False) for s in splits}
def embeddings():
    import onnxruntime as ort
    from tokenizers import Tokenizer
    cache=Path('results/embeddings.npz')
    if cache.exists():
        f=np.load(cache);return {s:f[s] for s in splits}
    opt=ort.SessionOptions();opt.intra_op_num_threads=5;opt.inter_op_num_threads=1
    enc=ort.InferenceSession('model/model.onnx',sess_options=opt,providers=['CPUExecutionProvider'])
    tok=Tokenizer.from_file('model/tokenizer.json');tok.enable_truncation(max_length=128);tok.enable_padding(pad_id=0,pad_token='[PAD]')
    result={}
    for s in splits:
        x=[];t=time.time()
        for start in range(0,len(texts[s]),32):
            batch=tok.encode_batch(texts[s][start:start+32])
            ids=np.array([b.ids for b in batch],dtype=np.int64)
            mask=np.array([b.attention_mask for b in batch],dtype=np.int64)
            typ=np.zeros_like(ids)
            inputs={'input_ids':ids,'attention_mask':mask,'token_type_ids':typ}
            out=enc.run(None,{i.name:inputs[i.name] for i in enc.get_inputs()})[0]
            if out.ndim==3:out=(out*mask[:,:,None]).sum(1)/np.maximum(mask.sum(1,keepdims=True),1)
            x.append(normalize(out))
            if start%1024==0:print('Embedding',s,start,'elapsed',round(time.time()-t),flush=True)
        result[s]=np.vstack(x)
    np.savez_compressed(cache,**result);return result
best_models={};records=[];validation_scores={}
def fit_candidates(name, feats, configs, method, tune):
    best=None
    for kwargs in configs:
        t=time.time()
        clf=OneVsRestClassifier(method(**kwargs),n_jobs=1)
        clf.fit(feats['train'],labels['train'])
        if method is LogisticRegression:
            v=clf.predict_proba(feats['validation']);threshold=np.full(8,.5)
        else:
            v=clf.decision_function(feats['validation']);threshold=np.zeros(8)
        if tune:threshold=threshold_tune(labels['validation'],v)
        val=metrics(labels['validation'],(v>=threshold).astype(int))
        rec={'family':name,'params':kwargs,'tuned':tune,'validation':val,'train_seconds':time.time()-t}
        records.append(rec)
        if best is None or val['macro_f1']>best[0]:
            best=(val['macro_f1'],clf,threshold,kwargs,v)
    _,clf,threshold,kwargs,v=best
    print(name,kwargs,'val',round(best[0],4),flush=True)
    best_models[name]=(clf,threshold,kwargs,feats,method)
    validation_scores[name]=(v,threshold)
def save_results():
    rows=[];preds={}
    for name,(model,th,params,feats,method) in best_models.items():
        v=validation_scores[name][0]
        
        test=model.predict_proba(feats['test']) if method is LogisticRegression else model.decision_function(feats['test'])
        pred=(test>=th).astype(int);preds[name]=pred
        row={'model':name,'params':params,'thresholds':th.tolist(),'validation':metrics(labels['validation'],(v>=th).astype(int)),'test':metrics(labels['test'],pred)}
        rows.append(row)
    winner=max(rows,key=lambda r:r['validation']['macro_f1'])['model']
    p=preds[winner]; y=labels['test']
    per=[{'name':n,'support':int(y[:,i].sum()),'precision':float(precision_score(y[:,i],p[:,i],zero_division=0)), 'recall':float(recall_score(y[:,i],p[:,i],zero_division=0)), 'f1':float(f1_score(y[:,i],p[:,i],zero_division=0))} for i,n in enumerate(NAMES)]
    examples=[]
    for i in range(len(y)):
        if np.any(y[i]!=p[i]) and len(examples)<10:
            examples.append({'row':i,'text':texts['test'][i],'true':[NAMES[j] for j in np.flatnonzero(y[i])],'pred':[NAMES[j] for j in np.flatnonzero(p[i])]})
    correct=[i for i in range(len(y)) if np.any(y[i]) and (y[i]==p[i]).all()]
    for i in correct[:5]:examples.append({'row':i,'text':texts['test'][i],'true':[NAMES[j] for j in np.flatnonzero(y[i])],'pred':[NAMES[j] for j in np.flatnonzero(p[i])]})
    result={'splits':stats(),'label_names':NAMES,'winner_selected_on_validation':winner,'models':rows,'per_class':per,'examples':examples,'validation_search':records}
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    joblib.dump({'word':word,'char':char,'model':best_models[winner][0],'thresholds':best_models[winner][1],'winner':winner,'label_names':NAMES},OUT/'classifier.joblib',compress=3)
    print('RESULTS',json.dumps([{r['model']:r['test']} for r in rows]),'WINNER',winner,flush=True)
    fig,ax=plt.subplots(figsize=(10,4.5));xs=np.arange(len(rows));ax.bar(xs-.18,[r['test']['micro_f1']*100 for r in rows],.36,label='Micro-F1');ax.bar(xs+.18,[r['test']['macro_f1']*100 for r in rows],.36,label='Macro-F1');ax.set_xticks(xs,[r['model'] for r in rows],rotation=15,ha='right');ax.set_ylabel('F1 (%)');ax.set_ylim(0,105);ax.legend();ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.4));xx=np.arange(8);ax.barh(xx,[d['f1']*100 for d in per],color='#267f9c');ax.set_yticks(xx,[d['name'] for d in per]);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('F1 (%)');ax.grid(axis='x',alpha=.25);fig.tight_layout();fig.savefig(OUT/'per_class.png',dpi=180);plt.close(fig)
if __name__=='__main__':
    base=[{'C':1.0,'max_iter':1000,'random_state':42}]
    fit_candidates('Word TF-IDF + LR',features['word'],base,LogisticRegression,False)
    fit_candidates('Word TF-IDF + SVM',features['word'],[{'C':c,'class_weight':cw,'random_state':42,'max_iter':5000} for c in [.3,1,3] for cw in [None,'balanced']],LinearSVC,False)
    fit_candidates('Word+char SVM tuned',features['wordchar'],[{'C':c,'class_weight':cw,'random_state':42,'max_iter':5000} for c in [.3,1,3,10] for cw in [None,'balanced']],LinearSVC,True)
    if '--sparse-only' not in sys.argv:
        dense=embeddings()
        fit_candidates('MiniLM + LR tuned',dense,[{'C':c,'class_weight':cw,'max_iter':1000,'random_state':42} for c in [.3,1,3,10,30] for cw in [None,'balanced']],LogisticRegression,True)
        hybrid={s:normalize(hstack([features['wordchar'][s],csr_matrix(dense[s])],format='csr')) for s in splits}
        fit_candidates('Hybrid SVM tuned',hybrid,[{'C':c,'class_weight':cw,'random_state':42,'max_iter':5000} for c in [.3,1,3,10] for cw in [None,'balanced']],LinearSVC,True)
    save_results()
