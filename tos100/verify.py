import json, hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score
a=json.loads(Path('audit.json').read_text())
p=np.load('oof_predictions.npz')
df=pd.read_csv('source_memnet/local_database/ToS_100/dataset.csv')
folds=json.load(open('source_memnet/prebuilt_folds/tos_100_splits_10_kfold.json'))
r=pd.read_csv('metrics_by_fold.csv'); groups=df.document_ID.to_numpy()
assert p['predictions'].shape==(20417,5,5)
assert np.array_equal(df[p['categories'].tolist()].to_numpy(),p['labels'])
for f,sp in folds.items():
    tr=np.isin(groups,sp['train']); te=np.isin(groups,sp['test'])
    assert not np.any(tr&te)
    for i,m in enumerate(p['methods']):
        for j,c in enumerate(p['categories']):
            expected=r[(r.fold==f)&(r.method==m)&(r.category==c)].f1.item()
            computed=f1_score(p['labels'][te,j],p['predictions'][te,i,j],zero_division=0)
            assert abs(expected-computed)<1e-10
for name,sha in a['sha256'].items():
    if Path(name).exists(): assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
print("Verified 250 per-fold F1 values, exact held-out labels and available file hashes.")
print(r.groupby('method').f1.mean())
