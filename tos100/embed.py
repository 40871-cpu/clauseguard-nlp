from pathlib import Path
import numpy as np, pandas as pd, onnxruntime as ort
from tokenizers import Tokenizer
root=Path('source_memnet/local_database')
df=pd.read_csv(root/'ToS_100/dataset.csv')
cats=['A','CH','CR','LTD','TER']
rules=[line.strip() for c in cats for line in (root/'KB'/f'{c}_KB.txt').read_text().splitlines() if line.strip()]
texts=df.text.tolist()+rules
tok=Tokenizer.from_file('minilm/tokenizer.json')
tok.enable_truncation(max_length=128)
tok.enable_padding()
opt=ort.SessionOptions();opt.intra_op_num_threads=6;opt.inter_op_num_threads=1
session=ort.InferenceSession('minilm/onnx/model_quint8_avx2.onnx',sess_options=opt,providers=['CPUExecutionProvider'])
names={i.name for i in session.get_inputs()}
out=[]
for j in range(0,len(texts),64):
    enc=tok.encode_batch(texts[j:j+64])
    ids=np.array([e.ids for e in enc],dtype=np.int64)
    mask=np.array([e.attention_mask for e in enc],dtype=np.int64)
    batch=dict(input_ids=ids,attention_mask=mask,token_type_ids=np.zeros_like(ids))
    result=session.run(None,{k:v for k,v in batch.items() if k in names})[0]
    e=(result*mask[:,:,None]).sum(1)/np.maximum(mask.sum(1)[:,None],1) if result.ndim==3 else result
    e=e/np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-12)
    out.append(e.astype('float32'))
    if j%1024==0: print(j,len(texts),flush=True)
e=np.concatenate(out)
np.save('embeddings.npy',e[:len(df)])
np.save('rule_similarity.npy',e[:len(df)]@e[len(df):].T)
print('Saved',e.shape,flush=True)
