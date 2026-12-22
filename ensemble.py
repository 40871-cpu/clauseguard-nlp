from pathlib import Path
import json
import numpy as np
import joblib,pyarrow.parquet as pq
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import normalize
from scipy.sparse import hstack,csr_matrix
from sklearn.metrics import f1_score,precision_recall_curve
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
def load(s):
    t=pq.read_table(ROOT/f'data/{s}.parquet')
    x=t['text'].to_pylist();y=np.zeros((len(x),8),int)
    for i,z in enumerate(t['labels'].to_pylist()):y[i,z]=1
    return x,y
def score_metrics(y,p):
    a=np.c_[y,y.sum(1)==0];b=np.c_[p,p.sum(1)==0]
    return {'micro_f1':float(f1_score(a,b,average='micro',zero_division=0)),'macro_f1':float(f1_score(a,b,average='macro',zero_division=0)),'risk_macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),'risk_micro_f1':float(f1_score(y,p,average='micro',zero_division=0)),'exact_match':float((y==p).all(1).mean())}
def tune(y,s):
    ts=[]
    for i in range(8):
        p,r,t=precision_recall_curve(y[:,i],s[:,i]);f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
        ii=np.flatnonzero(np.isclose(f,max(f)));ts.append(t[ii[len(ii)//2]])
    return np.array(ts)
def main():
    official=json.loads((OUT/'metrics.json').read_text())
    bundle=joblib.load(OUT/'classifier.joblib')
    assert bundle['winner']=='Hybrid SVM tuned'
    base=next(z for z in official['models'] if z['model']=='Word TF-IDF + SVM')
    tr,yt=load('train')
    baseline=OneVsRestClassifier(LinearSVC(**base['params'])).fit(bundle['word'].transform(tr),yt)
    joblib.dump(baseline,OUT/'word_svm.joblib',compress=3)
    emb=np.load(OUT/'embeddings.npz');lp=np.load(OUT/'legal_predictions.npz')
    def get(s):
        t,y=load(s);w=bundle['word'].transform(t);c=bundle['char'].transform(t)
        wc=normalize(hstack([w,c],format='csr'));h=normalize(hstack([wc,csr_matrix(emb[s])],format='csr'))
        return np.stack([baseline.decision_function(w),bundle['model'].decision_function(h),np.log(np.clip(lp[s],1e-6,1-1e-6)/(1-np.clip(lp[s],1e-6,1-1e-6)))]),y
    val,yv=get('validation');mu=val.mean(axis=1);sd=np.maximum(val.std(axis=1),1e-8)
    z=(val-mu[:,None,:])/sd[:,None,:]
    candidates=[];best=None
    for i in range(4):
        for j in range(4-i):
            k=4-i-j
            if k==4 or k==0:continue
            w=np.array([i,j,k])/4
            score=(z*w[:,None,None]).sum(0);th=tune(yv,score);v=score_metrics(yv,(score>=th).astype(int))
            candidates.append({'weights':w.tolist(),'validation':v})
            if best is None or v['macro_f1']>best[0]:best=(v['macro_f1'],w,th,v)
    _,w,th,v=best
    test,y=get('test');score=(((test-mu[:,None,:])/sd[:,None,:])*w[:,None,None]).sum(0)
    result={'model':'Calibrated score ensemble','validation':v,'test':score_metrics(y,(score>=th).astype(int)),'weights':w.tolist(),'thresholds':th.tolist(),'mean':mu.tolist(),'std':sd.tolist(),'candidates':candidates}
    (OUT/'ensemble_metrics.json').write_text(json.dumps(result,indent=2));np.savez_compressed(OUT/'ensemble_predictions.npz',validation=(z*w[:,None,None]).sum(0),test=score)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
