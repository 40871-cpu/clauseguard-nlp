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
        tr,va,te=split_rows(d,sp)
        s=scores(tr,np.r_[va,te])
        v=s[:len(va)]
        thresholds=np.zeros((4,5))
        for j in range(4):
            for k,c in enumerate(cats):
                p,h,t=precision_recall_curve(d[c].to_numpy()[va],v[:,j,k])
                thresholds[j,k]=t[np.argmax(2*p[:-1]*h[:-1]/np.maximum(1e-12,p[:-1]+h[:-1]))]
        np.savez_compressed('released_'+f+'.npz',train=tr,validation=va,test=te,
                            val_scores=v,test_scores=s[len(va):],thresholds=thresholds)
        print(f,len(tr),len(va),len(te),'frozen',flush=True)

def split_rows(d,sp):
    # Call the pinned authors' actual method without importing legacy TensorFlow.
    import ast,types
    src=ast.parse((root/'data_loader.py').read_text())
    cls=next(n for n in src.body if isinstance(n,ast.ClassDef) and n.name=='DataHandle')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_split')
    env={'np':np}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'data_loader.py','exec'),env)
    cfg=json.loads((root/'configs/cv_test_config.json').read_text())
    tr,va,te=env['get_split'](types.SimpleNamespace(data=d),sp[cfg['cv_held_out_key']],
                              cfg['split_key'],cfg['validation_percentage'])
    assert not set(te.document_ID)&(set(tr.document_ID)|set(va.document_ID))
    a=np.flatnonzero(d.document_ID.isin(sp['train']))
    n=int(len(a)*.2)
    assert np.array_equal(tr.index,a[:-n]) and np.array_equal(va.index,a[-n:])
    return tuple(x.index.to_numpy() for x in (tr,va,te))
if __name__=='__main__': fit()
