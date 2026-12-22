"""Check original splits, locked thresholds, positive F1 and all 200 predictions sets."""
from released import data,split_rows,cats,methods,root
import numpy as np,pandas as pd,sys,json,hashlib
from pathlib import Path
from sklearn.metrics import f1_score
d,folds=data()
for name,h in json.load(open('../audit.json'))['sha256'].items():
    if name.startswith('source_memnet/'): assert hashlib.sha256((Path('..')/name).read_bytes()).hexdigest()==h
build='--rebuild' in sys.argv
if build:
    p=np.zeros((len(d),4,5),np.uint8)
    locks=np.zeros((10,4,5))
else:
    z=np.load('released_predictions.npz')
    p,locks=z['pred'],z['thresholds']
seen=np.zeros(len(d),int)
rows=[]; splits=[]
for i,(f,sp) in enumerate(sorted(folds.items())):
    a,v,b=split_rows(d,sp)
    seen[b]+=1
    splits.append([f,len(a),len(v),len(b),len(set(d.document_ID[a])&set(d.document_ID[v])),int(d.text[b].isin(d.text[a]).sum())])
    if build:
        u=np.load('released_'+f+'.npz')
        for key,ix in zip(['train','validation','test'],[a,v,b]): assert np.array_equal(u[key],ix)
        locks[i]=u['thresholds']
        p[b]=u['test_scores']>=locks[i]
    for j,m in enumerate(methods):
        for k,c in enumerate(cats):
            if build:
                s=u['val_scores'][:,j,k]
                order=np.argsort(-s)
                truth=d[c].to_numpy()[v][order]
                ends=np.r_[np.diff(s[order])!=0,True]
                fs=(2*truth.cumsum()/(truth.sum()+np.arange(1,len(v)+1)))[ends]
                assert np.isclose(fs.max(),f1_score(d[c].iloc[v],s>=locks[i,j,k]),rtol=0,atol=1e-12)
            y=d[c].to_numpy()[b].astype(bool)
            h=p[b,j,k].astype(bool)
            tp=int((h&y).sum()); fp=int((h&~y).sum()); fn=int((~h&y).sum())
            score=2*tp/(2*tp+fp+fn)
            assert abs(score-f1_score(y,h))<1e-12
            rows.append([f,m,c,locks[i,j,k],tp,fp,fn,score])
assert (seen==1).all()
r=pd.DataFrame(rows,columns='fold method label threshold tp fp fn f1'.split())
q=pd.DataFrame(splits,columns='fold train validation test shared_train_val_docs test_text_in_train'.split())
table=r.groupby(['method','label']).f1.mean().unstack().loc[methods,cats]*100
table['Mean']=table.mean(axis=1)
if build:
    np.savez_compressed('released_predictions.npz',pred=p,thresholds=locks,methods=methods,categories=cats)
    r.to_csv('released_scores.csv',index=False)
    q.to_csv('released_splits.csv',index=False)
    Path('released_results.json').write_text(json.dumps(table.to_dict('index'),indent=2)+'\n')
else:
    pd.testing.assert_frame_equal(r,pd.read_csv('released_scores.csv'))
    pd.testing.assert_frame_equal(q,pd.read_csv('released_splits.csv'))
    assert table.to_dict('index')==json.load(open('released_results.json'))
print(table.round(4));print(q.sum(numeric_only=True))
