from pathlib import Path
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('OMP_NUM_THREADS','6')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import json,time,random,numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from transformers import AutoTokenizer,AutoModel
import pyarrow.parquet as pq
from sklearn.metrics import f1_score,precision_recall_curve
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
SEED=42
torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED);torch.set_num_threads(6)
LABELS=['Limitation of liability','Unilateral termination','Unilateral change','Content removal','Contract by using','Choice of law','Jurisdiction','Arbitration']
def load(split):
    table=pq.read_table(f'data/{split}.parquet')
    texts=table['text'].to_pylist(); y=np.zeros((len(texts),8),np.float32)
    for i,labels in enumerate(table['labels'].to_pylist()):y[i,labels]=1
    return texts,y
class Clauses(Dataset):
    def __init__(self,split,tok):
        self.text,self.y=load(split)
        self.data=tok(self.text,truncation=True,max_length=128,padding=False)
    def __len__(self):return len(self.y)
    def __getitem__(self,i):return {k:v[i] for k,v in self.data.items()},self.y[i]
class LegalClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=AutoModel.from_pretrained('legal_model',local_files_only=True)
        self.dropout=nn.Dropout(.1)
        self.head=nn.Linear(self.encoder.config.hidden_size,8)
        for p in self.encoder.parameters():p.requires_grad=False
        for layer in self.encoder.encoder.layer[-2:]:
            for p in layer.parameters():p.requires_grad=True
    def train(self,mode=True):
        super().train(mode)
        self.encoder.embeddings.eval()
        for l in self.encoder.encoder.layer[:-2]:l.eval()
        return self
    def forward(self,**x):
        h=self.encoder(**x).last_hidden_state[:,0]
        return self.head(self.dropout(h))
def with_none(y):return np.c_[y,y.sum(1)==0]
def metrics(y,p):
    yt,yp=with_none(y),with_none(p)
    return {'micro_f1':float(f1_score(yt,yp,average='micro',zero_division=0)),'macro_f1':float(f1_score(yt,yp,average='macro',zero_division=0)),'risk_macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),'risk_micro_f1':float(f1_score(y,p,average='micro',zero_division=0)),'exact_match':float((y==p).all(1).mean())}
def tune(y,scores):
    ts=[]
    for i in range(8):
        p,r,t=precision_recall_curve(y[:,i],scores[:,i]);f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
        ii=np.flatnonzero(np.isclose(f,max(f)));ts.append(t[ii[len(ii)//2]])
    return np.array(ts)
@torch.no_grad()
def infer(model,loader):
    model.eval()
    return np.concatenate([model(**x).sigmoid().numpy() for x,_ in loader])
def main():
    tok=AutoTokenizer.from_pretrained('legal_model',local_files_only=True)
    def collate(batch):
        x,y=zip(*batch);return tok.pad(list(x),return_tensors='pt'),torch.tensor(np.stack(y))
    data={s:Clauses(s,tok) for s in ['train','validation','test']}
    tr=DataLoader(data['train'],batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(SEED),collate_fn=collate)
    ev={s:DataLoader(data[s],batch_size=64,collate_fn=collate) for s in ['validation','test']}
    model=LegalClassifier()
    print('Trainable',sum(p.numel() for p in model.parameters() if p.requires_grad),'total',sum(p.numel() for p in model.parameters()),flush=True)
    opt=torch.optim.AdamW([{'params':[p for p in model.encoder.parameters() if p.requires_grad],'lr':5e-5},{'params':model.head.parameters(),'lr':5e-4}],weight_decay=.01)
    y=data['train'].y;weights=torch.tensor(np.sqrt((len(y)-y.sum(0))/y.sum(0)),dtype=torch.float)
    lossfn=nn.BCEWithLogitsLoss(pos_weight=weights)
    best=-1;history=[]
    for epoch in range(1,5):
        start=time.time();model.train();running=0
        for i,(x,y) in enumerate(tr):
            opt.zero_grad();loss=lossfn(model(**x),y);loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0);opt.step();running+=loss.item()
            if i%40==0:print('epoch',epoch,'step',i,'of',len(tr),'elapsed',round(time.time()-start),flush=True)
        v=infer(model,ev['validation']);yv=data['validation'].y;threshold=tune(yv,v)
        val=metrics(yv,(v>=threshold).astype(int));row={'epoch':epoch,'train_loss':running/len(tr),'validation':val,'seconds':time.time()-start}
        history.append(row);print('epoch result',row,flush=True)
        if val['macro_f1']>best:
            best=val['macro_f1'];delta={n:p.detach().cpu().half() for n,p in model.named_parameters() if p.requires_grad}
            torch.save({'delta':delta,'thresholds':threshold.tolist(),'epoch':epoch,'validation':val},'results/legal_delta.pt')
        Path('results/legal_history.json').write_text(json.dumps(history,indent=2))
    saved=torch.load('results/legal_delta.pt',weights_only=True);model.load_state_dict(saved['delta'],strict=False)
    thresholds=np.array(saved['thresholds'])
    v=infer(model,ev['validation']);test=infer(model,ev['test']);yt=data['test'].y;pred=(test>=thresholds).astype(int)
    result={'model':'LegalBERT-small partial fine-tune','validation':metrics(data['validation'].y,(v>=thresholds).astype(int)),'test':metrics(yt,pred),'epoch':saved['epoch'],'thresholds':thresholds.tolist(),'history':history,'pos_weight':weights.tolist(),'trainable_params':sum(p.numel() for p in model.parameters() if p.requires_grad),'total_params':sum(p.numel() for p in model.parameters())}
    Path('results/legal_metrics.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed('results/legal_predictions.npz',test=test,validation=v)
    print('LEGAL RESULT',json.dumps(result),flush=True)
if __name__=='__main__':main()
