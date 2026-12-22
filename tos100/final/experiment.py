"""Predeclared outer evaluation. Fit stores scores without computing outer metrics."""
import numpy as np, pandas as pd, json, hashlib, sys
from pathlib import Path
from scipy.sparse import hstack,csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer, HashingVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_recall_curve
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
cats=['A','CH','CR','LTD','TER']
methods=['word','dense','fusion','guided']
root=Path('../source_memnet')
def data():
    d=pd.read_csv(root/'local_database/ToS_100/dataset.csv')
    folds=json.loads((root/'prebuilt_folds/tos_100_splits_10_kfold.json').read_text())
    return d,folds
def fit():
    d,folds=data()
    g=d.document_ID.to_numpy()
    z=np.load('vectors.npy')
    assert z.shape==(len(d)+78,384) and np.isfinite(z).all()
    e=z[:len(d)]
    r=e@z[len(d):].T
    x=HashingVectorizer(n_features=2**18,alternate_sign=False,norm=None,ngram_range=(1,2),dtype=np.float32).transform(d.text)
    def scores(a,b):
        w=TfidfTransformer(sublinear_tf=True).fit(x[a]).transform(x)
        q=StandardScaler().fit(r[a]).transform(r)/np.sqrt(78)
        fused=hstack([w,csr_matrix(.65*e)],format='csr')
        matrices=[w,e,fused,hstack([fused,.25*csr_matrix(q)],format='csr')]
        out=np.empty((len(b),4,5))
        for j,m in enumerate(matrices):
            train,test=m[a],m[b]
            for k,c in enumerate(cats):
                clf=LinearSVC(C=1,dual=True,class_weight=None,random_state=42,max_iter=3000)
                clf.fit(train,d[c].to_numpy()[a])
                out[:,j,k]=clf.decision_function(test)
        return out
    for f,sp in sorted(folds.items()):
        dest=Path(f+'.npz')
        if dest.exists(): continue
        a,b=[np.flatnonzero(np.isin(g,sp[s])) for s in ('train','test')]
        assert not set(g[a])&set(g[b]) and len(a)+len(b)==len(d)
        oof=np.full((len(a),4,5),np.nan)
        split=np.full(len(a),-1)
        for i,(tr,va) in enumerate(GroupKFold(5).split(a,groups=g[a])):
            assert not set(g[a[tr]])&set(g[a[va]])
            oof[va]=scores(a[tr],a[va])
            split[va]=i
        assert np.isfinite(oof).all()
        thresholds=np.zeros((4,5))
        for j in range(4):
            for k,c in enumerate(cats):
                p,h,t=precision_recall_curve(d[c].to_numpy()[a],oof[:,j,k])
                thresholds[j,k]=t[np.argmax(2*p[:-1]*h[:-1]/np.maximum(1e-12,p[:-1]+h[:-1]))]
        Path(f+'.json').write_text(json.dumps(dict(thresholds=thresholds.tolist(),methods=methods,categories=cats),indent=2))
        s=scores(a,b)
        np.savez_compressed(dest,rows=b,scores=s,inner_rows=a,inner_split=split,validation=oof)
        print(f,'locked and predicted',flush=True)
if __name__=='__main__': fit()
