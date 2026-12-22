"""Rebuild predictions from locked thresholds or independently score the compact archive."""
import json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,precision_recall_curve
from experiment import data,cats,methods,root
d,folds=data()
g=d.document_ID.to_numpy()
y=d[cats].to_numpy(int)
audit=json.load(open('../audit.json'))
for name,sha in audit['sha256'].items():
    if name.startswith('source_memnet/'): assert hashlib.sha256((Path('..')/name).read_bytes()).hexdigest()==sha
for line in Path('protocol.sha256').read_text().splitlines():
    sha,name=line.split()
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
rebuild='--rebuild' in sys.argv
pred=np.zeros((len(d),4,5),np.uint8) if rebuild else np.load('predictions.npz')['pred']
assert pred.shape==(20417,4,5) and np.isin(pred,[0,1]).all()
seen=np.zeros(len(d),bool)
ids=np.full(len(d),-1)
rows=[]
for i,(f,sp) in enumerate(sorted(folds.items())):
    a,b=[np.flatnonzero(np.isin(g,sp[s])) for s in ('train','test')]
    assert len(set(g[a]))==90 and len(set(g[b]))==10
    assert not set(g[a])&set(g[b]) and (ids[b]==-1).all()
    ids[b]=i
    seen[b]=d.text.iloc[b].isin(d.text.iloc[a])
    if rebuild:
        v=np.load(f+'.npz')
        assert np.array_equal(a,v['inner_rows']) and np.array_equal(b,v['rows'])
        z=v['inner_split']
        for ix in range(5):
            assert len(set(g[a[z==ix]]))==18 and not set(g[a[z==ix]])&set(g[a[z!=ix]])
        t=np.array(json.load(open(f+'.json'))['thresholds'])
        for j in range(4):
            for k in range(5):
                p,r,grid=precision_recall_curve(y[a,k],v['validation'][:,j,k])
                assert t[j,k]==grid[np.argmax(2*p[:-1]*r[:-1]/np.maximum(1e-12,p[:-1]+r[:-1]))]
        pred[b]=(v['scores']>=t)
    for j,m in enumerate(methods):
        for k,c in enumerate(cats):
            h=pred[b,j,k].astype(bool)
            ref=y[b,k].astype(bool)
            tp=int(sum(h&ref));fp=int(sum(h&~ref));fn=int(sum(~h&ref))
            score=2*tp/(2*tp+fp+fn)
            assert abs(score-f1_score(ref,h))<1e-12
            keep=~seen[b]
            rows.append(dict(fold=f,method=m,category=c,tp=tp,fp=fp,fn=fn,f1=score,novel_f1=f1_score(ref[keep],h[keep],zero_division=0)))
assert (ids>=0).all()
if rebuild: np.savez_compressed('predictions.npz',pred=pred,fold=ids,methods=methods,categories=cats)
r=pd.DataFrame(rows)
table=r.groupby(['method','category']).f1.mean().unstack()[cats].loc[methods]
table['Mean']=table.mean(axis=1)
print((100*table).round(3))
fold=r.groupby(['fold','method']).f1.mean().unstack()
diff=fold.guided-fold.fusion
rng=np.random.default_rng(42)
def ci(x): return np.percentile(rng.choice(x,size=(10000,10)).mean(1),[2.5,97.5]).tolist()
summary=dict(scores=table.to_dict('index'),duplicates=int(seen.sum()),novel=r.groupby('method').novel_f1.mean().to_dict(),guided_ci=ci(fold.guided),paired_ci=ci(diff),wins=int((diff>0).sum()),support=y.sum(0).tolist(),positive_rows=int(y.any(1).sum()))
if rebuild:
    r.to_csv('scores.csv',index=False)
    Path('results.json').write_text(json.dumps(summary,indent=2)+'\n')
else:
    assert summary==json.load(open('results.json'))
    pd.testing.assert_frame_equal(r,pd.read_csv('scores.csv'))
print(r[r.method=='guided'].groupby('category')[['tp','fp','fn']].sum())
print({k:v for k,v in summary.items() if k!='scores'})
