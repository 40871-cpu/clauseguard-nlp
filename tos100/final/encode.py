"""Frozen sentence vectors. Run from tos100/final."""
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel
root=Path('../source_memnet/local_database')
texts=pd.read_csv(root/'ToS_100/dataset.csv',usecols=['text']).text.tolist()
rules=[s.strip() for c in ['A','CH','CR','LTD','TER'] for s in (root/'KB'/f'{c}_KB.txt').read_text().splitlines() if s.strip()]
name='sentence-transformers/all-MiniLM-L6-v2'
rev='c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
device='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
tok=AutoTokenizer.from_pretrained(name,revision=rev)
model=AutoModel.from_pretrained(name,revision=rev).eval().to(device)
print(device,len(texts),len(rules),flush=True)
seq=texts+rules
order=np.argsort([len(t) for t in seq],kind='stable')
z=np.empty((len(seq),384),np.float32)
with torch.inference_mode():
    for i in range(0,len(seq),64):
        ix=order[i:i+64]
        x=tok([seq[k] for k in ix],padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
        h=model(**x).last_hidden_state
        z[ix]=torch.nn.functional.normalize((h*x.attention_mask.unsqueeze(-1)).sum(1)).cpu().numpy()
        if i%2048==0: print(i,flush=True)
np.save('vectors.npy',z)
print('done',z.shape)
