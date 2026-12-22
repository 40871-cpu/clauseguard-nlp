from pathlib import Path
import numpy as np,pandas as pd, json, time
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize,StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score,precision_recall_curve,precision_score,recall_score
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
root=Path('source_memnet/local_database')
df=pd.read_csv(root/'ToS_100/dataset.csv')
folds=json.load(open('source_memnet/prebuilt_folds/tos_100_splits_10_kfold.json'))
cats=['A','CH','CR','LTD','TER']
texts=df.text.to_numpy()
Y=df[cats].to_numpy(int)
groups=df.document_ID.to_numpy()
rules=[line.strip() for c in cats for line in (root/'KB'/f'{c}_KB.txt').read_text().splitlines() if line.strip()]
semantic=Path('embeddings.npy').exists() and Path('rule_similarity.npy').exists()
E=np.load('embeddings.npy') if semantic else None
R=np.load('rule_similarity.npy') if semantic else None
methods=['word_lr','word_char_svm','nb_svm','guideline_hybrid']+(['semantic_svm'] if semantic else [])
def cal(y,s):
    p,r,t=precision_recall_curve(y,s)
    f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
    i=int(np.argmax(f));return float(t[i]),float(f[i])
def stats(y,p):
    return dict(f1=float(f1_score(y,p,zero_division=0)),macro_binary=float(f1_score(y,p,average='macro',zero_division=0)),precision=float(precision_score(y,p,zero_division=0)),recall=float(recall_score(y,p,zero_division=0)),support=int(y.sum()))
rows=pd.read_csv('metrics_by_fold.csv').to_dict('records') if Path('metrics_by_fold.csv').exists() else []
predictions=pd.read_csv('predictions.csv').to_dict('records') if Path('predictions.csv').exists() else []
completed={f for f in folds if sum(1 for r in rows if r['fold']==f)==len(cats)*len(methods)}
for fold_no,(f,split) in enumerate(sorted(folds.items())):
    if f in completed:
        print('resuming: skipped completed',f,flush=True);continue
    rows=[r for r in rows if r['fold']!=f]; predictions=[r for r in predictions if r['fold']!=f]
    outer=np.flatnonzero(np.isin(groups,split['train']))
    test=np.flatnonzero(np.isin(groups,split['test']))
    assert not set(groups[outer])&set(groups[test])
    for tr_i,va_i in GroupShuffleSplit(n_splits=100,test_size=.2,random_state=610+fold_no).split(outer,groups=groups[outer]):
        tr,va=outer[tr_i],outer[va_i]
        if Y[va].sum(0).min()>=4 and Y[tr].sum(0).min()>=10:break
    else: raise RuntimeError('Validation support error')
    assert not set(groups[tr])&set(groups[va])
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=100000,dtype=np.float32).fit(texts[tr])
    c=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True,max_features=120000,dtype=np.float32).fit(texts[tr])
    W=w.transform(texts); C=c.transform(texts)
    X=normalize(sparse.hstack([W,C],format='csr'))
    kb_w=W@w.transform(rules).T
    kb_c=C@c.transform(rules).T
    sim=np.column_stack([kb_w.toarray(),kb_c.toarray()]+([R] if semantic else []))
    scaler=StandardScaler().fit(sim[tr]); sim_sparse=sparse.csr_matrix(scaler.transform(sim)/np.sqrt(sim.shape[1]))
    if semantic:
        ES=sparse.csr_matrix(E)
        G=sparse.hstack([X,ES,sim_sparse*.4],format='csr')
    else: G=sparse.hstack([X,sim_sparse*.4],format='csr')
    features={'word_lr':W,'word_char_svm':X,'guideline_hybrid':G}
    if semantic:features['semantic_svm']=ES
    for j,cat in enumerate(cats):
        y=Y[:,j]
        # NB log-count ratio as feature reweighting, fitted only on training data.
        a=np.asarray(X[tr[y[tr]==1]].sum(0)).ravel()+1
        b=np.asarray(X[tr[y[tr]==0]].sum(0)).ravel()+1
        ratio=np.log((a/a.sum())/(b/b.sum()))
        features['nb_svm']=X.multiply(np.abs(ratio)+.05).tocsr()
        for method in methods:
            Z=features[method]
            best=(-1,None,None,None)
            for Cval in [.3,1,3]:
                for cw in ['balanced',None]:
                    m=LogisticRegression(C=Cval,class_weight=cw,max_iter=500,solver='liblinear',random_state=42) if method=='word_lr' else LinearSVC(C=Cval,class_weight=cw,max_iter=3000,random_state=42)
                    m.fit(Z[tr],y[tr]); t,v=cal(y[va],m.decision_function(Z[va]))
                    if v>best[0]:best=(v,m,t,(Cval,cw))
            v,m,t,h=best
            p=m.decision_function(Z[test])>=t
            rows.append(dict(fold=f,category=cat,method=method,validation_f1=v,C=h[0],class_weight=h[1],threshold=t,**stats(y[test],p)))
            predictions.extend(dict(fold=f,category=cat,method=method,row=int(i),label=int(a),prediction=int(b)) for i,a,b in zip(test,y[test],p))
    pd.DataFrame(rows).to_csv('metrics_by_fold.csv',index=False)
    pd.DataFrame(predictions).to_csv('predictions.csv',index=False)
    print('completed',f, 'semantic',semantic, pd.DataFrame(rows).groupby('method').f1.mean().round(4).to_dict(),flush=True)
r=pd.DataFrame(rows)
summary=r.groupby(['method','category'])[['f1','macro_binary','precision','recall']].mean().reset_index()
summary.to_csv('summary.csv',index=False)
print(summary.to_string(index=False),flush=True)
print('Overall',summary.groupby('method').f1.mean().to_dict(),flush=True)
